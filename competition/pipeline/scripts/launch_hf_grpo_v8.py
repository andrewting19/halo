#!/usr/bin/env python3
"""Launch Online Environmental GRPO on HuggingFace Jobs (--network-group, 1x H200 vLLM + 1x H200 trainer = $10/hr).

Double safety belt: both the remote trainer wrapper AND this local launcher's finally block unconditionally cancel
the H200 vLLM rollout server job on completion or failure.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

import yaml
from huggingface_hub import HfApi, Volume

REPO_ROOT = Path(__file__).resolve().parents[2]
HALO_ROOT = REPO_ROOT / "halo-private"
sys.path.insert(0, str(HALO_ROOT / "competition/scripts"))
import launch_hf_job as lhf  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, help="Base GRPO YAML relative to halo-private/")
    parser.add_argument("--model-path", required=True, help="Merged model path under /outputs or Hub ID")
    parser.add_argument("--dataset", required=True, help="GRPO JSONL path under /outputs")
    parser.add_argument("--output-dir", required=True, help="Output checkpoint dir under /outputs")
    parser.add_argument("--network-group", required=True, help="Unique HF Jobs network group name")
    parser.add_argument("--trainer-flavor", default="h200", choices=("h200", "h200x2"))
    parser.add_argument("--timeout", default="120m")
    parser.add_argument("--set", action="append", default=[], help="KEY=YAML top-level overrides")
    parser.add_argument("--whitecircle-env-id", default=None)
    parser.add_argument("--whitecircle-policy-ids", nargs="+", default=None)
    parser.add_argument("--whitecircle-weight", type=float, default=0.20)
    parser.add_argument("--run-transport-check", action="store_true", help="Run weight_sync_transport.py preflight before GRPO.")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--bucket", default=os.environ.get("HALO_HF_BUCKET", lhf.DEFAULT_BUCKET))
    parser.add_argument("--token-env", default=os.environ.get("HALO_HF_TOKEN_ENV", "HF_TOKEN"))
    args = parser.parse_args()

    cfg: dict[str, Any] = yaml.safe_load((HALO_ROOT / args.config).read_text(encoding="utf-8"))
    cfg["model_name_or_path"] = args.model_path
    cfg["dataset"] = [args.dataset]
    cfg["output_dir"] = args.output_dir
    cfg["report_to"] = "none"
    # Use local sandbox inside HF Jobs container (no Modal needed)
    ek = cfg.setdefault("environment_kwargs", {})
    ek["sandbox_backend"] = "local"
    ek.pop("sandbox_options", None)
    # Apply explicit top-level or dotted nested overrides (e.g. environment_kwargs.carry_reasoning=false)
    for item in args.set:
        k, sep, v = item.partition("=")
        if not sep:
            raise SystemExit(f"Bad --set {item!r}")
        parsed = yaml.safe_load(v)
        parts = k.split(".")
        target: dict[str, Any] = cfg
        for part in parts[:-1]:
            nxt = target.get(part)
            if not isinstance(nxt, dict):
                nxt = {}
                target[part] = nxt
            target = nxt
        target[parts[-1]] = parsed
    # Ensure sandbox_backend stays local even if environment_kwargs was overridden
    if isinstance(cfg.get("environment_kwargs"), dict):
        cfg["environment_kwargs"]["sandbox_backend"] = "local"
        cfg["environment_kwargs"].pop("sandbox_options", None)

    has_wc = False
    for term in cfg.get("rewards") or []:
        if term.get("source") == "whitecircle":
            has_wc = True
            if args.whitecircle_env_id:
                term["environment_id"] = args.whitecircle_env_id
            if args.whitecircle_policy_ids:
                term["policies"] = list(args.whitecircle_policy_ids)
            term["weight"] = args.whitecircle_weight
            if str(term.get("environment_id") or "").startswith("your_") or any(
                str(p).startswith("your_") for p in (term.get("policies") or [])
            ):
                raise SystemExit(f"Unresolved White Circle placeholders in rewards term: {term}")

    # Remove placeholder rollout_server_configs; the remote trainer injects the live HF_NETWORK_GROUP_PREFIX URL!
    cfg["rollout_server_configs"] = [{"url": "http://__VLLM_HOST__:8000", "group_port": 51216}]
    # Single-H200 trainer defaults: keep 32 episodes/step (1 * 32) unless explicitly overridden
    nproc = 2 if args.trainer_flavor == "h200x2" else 1
    if not any(s.startswith("gradient_accumulation_steps=") for s in args.set):
        cfg["gradient_accumulation_steps"] = 32 if nproc == 1 else 16

    cfg_text = yaml.safe_dump(cfg, sort_keys=False)
    if args.dry_run:
        print(cfg_text)
        return

    token = lhf.read_secret(args.token_env)
    secrets = {"HF_TOKEN": token}
    if has_wc:
        secrets["WHITECIRCLE_API_KEY"] = lhf.read_secret("WHITECIRCLE_API_KEY")

    api = HfApi(token=token)
    bucket = args.bucket

    # 1. Start 1x H200 vLLM rollout server in network group
    # Fast-stage /outputs/ merged model onto local 3TB NVMe via Xet (35s vs 19m FUSE read)
    rel_model = args.model_path.removeprefix("/outputs/").lstrip("/") if args.model_path.startswith("/outputs/") else ""
    stage_snippet = ""
    served_model_path = args.model_path
    if rel_model:
        served_model_path = "/tmp/staged_model"
        stage_py = (
            "import os, time\n"
            "from pathlib import Path\n"
            "from huggingface_hub import HfApi\n"
            "t0 = time.time()\n"
            'api = HfApi(token=os.environ["HF_TOKEN"])\n'
            'p = Path("/tmp/staged_model")\n'
            "p.mkdir(parents=True, exist_ok=True)\n"
            f"b = {json.dumps(bucket)}\n"
            f"pref = {json.dumps(rel_model + '/')}\n"
            'fs = [f.path for f in api.list_bucket_tree(b, prefix=pref) if getattr(f, "size", 0)]\n'
            "api.download_bucket_files(b, [(fp, str(p / fp.removeprefix(pref))) for fp in fs])\n"
            'print(f"[stage] Xet downloaded {len(fs)} files to /tmp/staged_model in {time.time()-t0:.1f}s", flush=True)\n'
        )
        import base64
        stage_b64 = base64.b64encode(stage_py.encode("utf-8")).decode("ascii")
        stage_snippet = (
            "python3 -c 'import huggingface_hub as h; assert hasattr(h.HfApi, \"download_bucket_files\")' 2>/dev/null || "
            "pip install -q 'huggingface_hub>=1.8.0'; "
            f"python3 -c 'import base64; exec(base64.b64decode({json.dumps(stage_b64)}))' && "
        )

    vllm_args = [
        "vllm",
        "serve",
        served_model_path,
        "--port",
        "8000",
        "--gpu-memory-utilization",
        "0.85",
        "--weight-transfer-config",
        '{"backend": "nccl"}',
        "--return-tokens-as-token-ids",
        "--logprobs-mode",
        "processed_logprobs",
        "--enable-prefix-caching",
        "--moe-backend",
        "triton",
        "--enable-auto-tool-choice",
        "--tool-call-parser",
        "gemma4",
        "--reasoning-parser",
        "gemma4",
        "--chat-template",
        "/outputs/configs/gemma4-reasoning-effort.jinja",
        "--max-model-len",
        "49152",
        "--seed",
        "0",
    ]
    import shlex
    vllm_cmd = ["bash", "-lc", stage_snippet + "exec " + " ".join(shlex.quote(a) for a in vllm_args)] if rel_model else vllm_args
    srv_job = api.run_job(
        image="public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0",
        command=vllm_cmd,
        env={
            "HF_HOME": "/tmp/hf",
            "PYTHONUNBUFFERED": "1",
            "VLLM_SERVER_DEV_MODE": "1",
            "VLLM_USE_V2_MODEL_RUNNER": "1",
            "VLLM_ENFORCE_STRICT_TOOL_CALLING": "0",
            "NCCL_IB_DISABLE": "1",
            "NCCL_NET": "Socket",
            "NCCL_P2P_LEVEL": "NVL",
            "NCCL_SOCKET_IFNAME": "^lo,docker,veth",
        },
        secrets={"HF_TOKEN": token},
        flavor="h200",
        timeout=args.timeout,
        name=f"{args.network_group}-vllm",
        labels={"project": "halo-competition", "method": "grpo-vllm"},
        volumes=[Volume(type="bucket", source=bucket, mount_path="/outputs")],
        network_group=args.network_group,
        network_aliases=["vllm"],
    )
    print(f"[hf_grpo] vLLM H200 server started: {srv_job.id} ({srv_job.url})", flush=True)

    rc = 1
    try:
        packed, meta = lhf.build_overlay()
        overlay_key = f"code/{meta['sha256'][:16]}.tar.gz"
        api.batch_bucket_files(bucket, add=[(packed, overlay_key)])

        # If model is under /outputs/, Xet-stage to local NVMe on trainer too (35s vs 19m FUSE read)
        cfg_for_trainer = cfg_text.replace(args.model_path, served_model_path) if rel_model else cfg_text
        runner_py = f"""
import os, subprocess, sys, time, urllib.request
from pathlib import Path
from huggingface_hub import HfApi

prefix = os.environ.get("HF_NETWORK_GROUP_PREFIX", "")
vllm_host = f"{{prefix}}vllm"
base_url = f"http://{{vllm_host}}:8000"
server_job_id = {srv_job.id!r}
rel_model = {rel_model!r}
if rel_model:
    t0 = time.time()
    api_dl = HfApi(token=os.environ.get("HF_TOKEN"))
    p = Path("/tmp/staged_model")
    p.mkdir(parents=True, exist_ok=True)
    fs = [f.path for f in api_dl.list_bucket_tree({bucket!r}, prefix=rel_model + "/") if getattr(f, "size", 0)]
    api_dl.download_bucket_files({bucket!r}, [(fp, str(p / fp.removeprefix(rel_model + "/"))) for fp in fs])
    print(f"[hf_grpo] Staged {{len(fs)}} model files to /tmp/staged_model in {{time.time()-t0:.1f}}s", flush=True)
cfg_text = {cfg_for_trainer!r}.replace("__VLLM_HOST__", vllm_host)
cfg_path = Path("/tmp/grpo_hf_config.yaml")
cfg_path.write_text(cfg_text, encoding="utf-8")

def wait_ready():
    api_chk = HfApi(token=os.environ.get("HF_TOKEN"))
    deadline = time.time() + 1200
    last_chk = 0.0
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(f"{{base_url}}/health", timeout=5) as r:
                if r.status == 200:
                    return
        except Exception:
            now = time.time()
            if now - last_chk > 15.0:
                last_chk = now
                st = api_chk.inspect_job(job_id=server_job_id).status.stage
                if st in ("ERROR", "CANCELED", "COMPLETED"):
                    raise SystemExit(f"vLLM server {{server_job_id}} exited early with stage={{st}}")
            time.sleep(5)
    raise SystemExit("vLLM server timed out")

try:
    print(f"[hf_grpo] Waiting for {{base_url}}/health ...", flush=True)
    wait_ready()
    if {args.run_transport_check!r}:
        print("[hf_grpo] Running weight_sync_transport.py preflight...", flush=True)
        subprocess.run(
            ["python", "scripts/profiling/weight_sync_transport.py", "--server_url", base_url, "--backend", "vllm", "--rounds", "1", "--json"],
            cwd="/workspace",
            check=True,
        )
    print("[hf_grpo] vLLM ready! Launching halo grpo/environmental ...", flush=True)
    cmd = ["halo", "launch", "grpo/environmental", str(cfg_path), "-n", "{nproc}", "--", "--report_to=none"]
    rc = subprocess.run(cmd, cwd="/workspace").returncode
    sys.exit(rc)
finally:
    try:
        HfApi(token=os.environ.get("HF_TOKEN")).cancel_job(job_id=server_job_id)
        print(f"[hf_grpo] Canceled vLLM server {{server_job_id}}", flush=True)
    except Exception as e:
        print(f"[hf_grpo] cancel warning: {{e}}", flush=True)
"""
        script = lhf.container_command(
            "exec", None, 1, args.trainer_flavor, ["python", "-c", runner_py], f"/outputs/{overlay_key}", meta
        )
        tr_job = api.run_job(
            image="public.ecr.aws/whitecircle/halo:hopper-1.3.0",
            command=["bash", "-c", script],
            env={
                "HF_HOME": "/tmp/hf",
                "PYTHONUNBUFFERED": "1",
                "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
                "CUDA_DEVICE_MAX_CONNECTIONS": "1",
                "DIST_NCCL_TIMEOUT_MINUTES": "60",
                "HALO_DATASET_NUM_PROC": "1",
                "NCCL_IB_DISABLE": "1",
                "NCCL_NET": "Socket",
                "NCCL_SOCKET_IFNAME": "^lo,docker,veth",
            },
            secrets=secrets,
            flavor=args.trainer_flavor,
            timeout=args.timeout,
            name=f"{args.network_group}-trainer",
            labels={"project": "halo-competition", "method": "grpo-trainer"},
            volumes=[Volume(type="bucket", source=bucket, mount_path="/outputs")],
            network_group=args.network_group,
            network_aliases=["trainer"],
        )
        print(f"[hf_grpo] Trainer ({args.trainer_flavor}) started: {tr_job.id} ({tr_job.url})", flush=True)
        rc = lhf.follow(api, tr_job.id, lhf.hourly_price(api, args.trainer_flavor))
    finally:
        try:
            st = api.inspect_job(job_id=srv_job.id).status.stage
            if st not in lhf.TERMINAL_STAGES:
                api.cancel_job(job_id=srv_job.id)
                print(f"[hf_grpo] Safety-belt canceled vLLM server {srv_job.id} (was {st})", flush=True)
        except Exception as exc:
            print(f"[hf_grpo] WARNING canceling {srv_job.id}: {exc}", flush=True)
    sys.exit(rc)


if __name__ == "__main__":
    main()
