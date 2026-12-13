#!/usr/bin/env python3
"""Launch locked 3-seed frozen final evaluations (eval_v4 + fresh_eval_v4 + general_check) on HF Jobs H200.

Supports both a standalone merged model under /outputs/ (fast-staged via Xet onto /tmp/staged_model in ~30s)
and optional comparison LoRA adapters mounted on the same vLLM server. Double auto-cancel safety belt stops the
H200 vLLM server on completion or error.
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import shlex
import sys
from pathlib import Path

from huggingface_hub import HfApi, Volume

REPO_ROOT = Path(__file__).resolve().parents[2]
HALO_ROOT = REPO_ROOT / "halo-private"
sys.path.insert(0, str(HALO_ROOT / "competition/scripts"))
import launch_hf_job as lhf  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-model", required=True, help="Merged model path under /outputs or Hub ID")
    parser.add_argument("--served-model-name", default="", help="Optional clean vLLM served model name")
    parser.add_argument("--lora", action="append", default=[], help="Optional comparison LoRA name=/outputs/path")
    parser.add_argument("--models", nargs="+", required=True, help="Specs like label=served_model[:all|one|none]")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--top-k", type=int, default=-1)
    parser.add_argument("--min-p", type=float, default=0.05)
    parser.add_argument("--also-top-p-1-model", default="", help="Optional model label to also score 1 seed at top_p=1.0, min_p=0.0")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--network-group", default="halo-final-frozen")
    parser.add_argument("--timeout", default="240m")
    parser.add_argument("--max-workers", type=int, default=32)
    parser.add_argument("--bucket", default=os.environ.get("HALO_HF_BUCKET", lhf.DEFAULT_BUCKET))
    parser.add_argument("--token-env", default=os.environ.get("HALO_HF_TOKEN_ENV", "HF_TOKEN"))
    args = parser.parse_args()

    token = lhf.read_secret(args.token_env)
    api = HfApi(token=token)
    bucket = args.bucket

    rel_model = args.base_model.removeprefix("/outputs/").lstrip("/") if args.base_model.startswith("/outputs/") else ""
    stage_snippet = ""
    served_path = args.base_model
    if rel_model:
        served_path = "/tmp/staged_model"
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
        stage_b64 = base64.b64encode(stage_py.encode("utf-8")).decode("ascii")
        stage_snippet = (
            "python3 -c 'import huggingface_hub as h; assert hasattr(h.HfApi, \"download_bucket_files\")' 2>/dev/null || "
            "pip install -q 'huggingface_hub>=1.8.0'; "
            f"python3 -c 'import base64; exec(base64.b64decode({json.dumps(stage_b64)}))' && "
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
    vllm_cmd = ["bash", "-lc", stage_snippet + "exec " + " ".join(shlex.quote(a) for a in vllm_args)] if rel_model else vllm_args

    srv_job = api.run_job(
        image="public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0",
        command=vllm_cmd,
        env={"HF_HOME": "/tmp/hf", "PYTHONUNBUFFERED": "1"},
        secrets={"HF_TOKEN": token},
        flavor="h200",
        timeout=args.timeout,
        name=f"{args.network_group}-vllm",
        labels={"project": "halo-competition", "method": "final-frozen-vllm"},
        volumes=[Volume(type="bucket", source=bucket, mount_path="/outputs")],
        network_group=args.network_group,
        network_aliases=["vllm"],
    )
    print(f"[final_eval] H200 vLLM server started: {srv_job.id} ({srv_job.url})", flush=True)

    rc = 1
    try:
        packed, meta = lhf.build_overlay()
        overlay_key = f"code/{meta['sha256'][:16]}.tar.gz"
        api.batch_bucket_files(bucket, add=[(packed, overlay_key)])

        client_py = f"""
import json, os, subprocess, sys, time, urllib.request
from pathlib import Path
from huggingface_hub import HfApi

prefix = os.environ.get("HF_NETWORK_GROUP_PREFIX", "")
base_url = f"http://{{prefix}}vllm:8000/v1"
server_job_id = {srv_job.id!r}
out_root = Path({args.output_dir!r})
out_root.mkdir(parents=True, exist_ok=True)
specs_raw = {json.dumps(args.models)}
seeds = {json.dumps([str(s) for s in args.seeds])}
top_p = {args.top_p!r}
top_k = {args.top_k!r}
min_p = {args.min_p!r}
max_workers = {args.max_workers!r}
also_top_p_1 = {args.also_top_p_1_model!r}

def wait_ready():
    api_chk = HfApi(token=os.environ.get("HF_TOKEN"))
    deadline = time.time() + 1200
    last_chk = 0.0
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(f"{{base_url}}/models", timeout=5) as r:
                if r.status == 200:
                    return [m["id"] for m in json.loads(r.read().decode("utf-8")).get("data") or []]
        except Exception:
            now = time.time()
            if now - last_chk > 15.0:
                last_chk = now
                st = api_chk.inspect_job(job_id=server_job_id).status.stage
                if st in ("ERROR", "CANCELED", "COMPLETED"):
                    raise SystemExit(f"vLLM server {{server_job_id}} exited early: {{st}}")
            time.sleep(5)
    raise SystemExit("vLLM timed out")

def _seed_ok(seed_dir):
    mf = seed_dir / "metrics.json"
    if not mf.is_file():
        return False
    m = json.loads(mf.read_text(encoding="utf-8"))
    return int(m.get("generation_errors", 0)) == 0

def run_split(model_name, carry_mode, ds_path, out_dir, run_seeds, tp, tk, mp):
    missing = [s for s in run_seeds if not _seed_ok(out_dir / f"seed{{s}}")]
    if not missing:
        print(f"[final_eval] cached {{out_dir}}", flush=True)
        return
    cfg = "competition/configs/gemma4-26b-a4b-audit-env-grpo-control-lora.yaml"
    if carry_mode in ("none", "one"):
        import yaml
        obj = yaml.safe_load((Path("/workspace") / cfg).read_text(encoding="utf-8"))
        ek = obj.setdefault("environment_kwargs", {{}})
        ek["carry_reasoning"] = carry_mode == "one"
        ek["carry_all_reasoning"] = False
        tmp = Path(f"/tmp/final_cfg_{{carry_mode}}.yaml")
        tmp.write_text(yaml.safe_dump(obj, sort_keys=False), encoding="utf-8")
        cfg = str(tmp)
    cmd = [
        sys.executable, "competition/eval/eval_audit.py",
        "--dataset", ds_path,
        "--base_url", base_url,
        "--model", model_name,
        "--seeds", *missing,
        "--max_workers", str(max_workers),
        "--training_config", cfg,
        "--temperature", "1.0",
        "--top_p", str(tp),
        "--max_turns", "16",
        "--reasoning_effort", "medium",
        "--sandbox_backend", "local",
        "--save_reasoning",
        "--env_kwargs", json.dumps({{"max_tool_calls_per_turn": 12}}),
        "--output_dir", str(out_dir),
    ]
    if tk is not None:
        cmd += ["--top_k", str(tk)]
    if mp > 0:
        cmd += ["--min_p", str(mp)]
    if carry_mode == "all":
        cmd.append("--carry_all_reasoning")
    elif carry_mode == "one":
        cmd.append("--carry_reasoning")
    print(f"[final_eval] running {{out_dir.name}} ({{model_name}}, carry={{carry_mode}}, seeds={{missing}}, tp={{tp}}, mp={{mp}})...", flush=True)
    subprocess.run(cmd, check=True, cwd="/workspace")
    for s in missing:
        mf = out_dir / f"seed{{s}}" / "metrics.json"
        m = json.loads(mf.read_text(encoding="utf-8"))
        if int(m.get("generation_errors", 0)) > 0:
            raise SystemExit(f"FATAL: {{mf}} has generation_errors={{m.get('generation_errors')}}")

try:
    served = wait_ready()
    print(f"[final_eval] vLLM ready! Served: {{served}}", flush=True)
    for raw in specs_raw:
        label, rhs = raw.split("=", 1)
        if ":" in rhs:
            mname, cmode = rhs.rsplit(":", 1)
        else:
            mname, cmode = rhs, "all"
        assert mname in served, f"{{mname!r}} not in {{served}}"
        mdir = out_root / label
        mdir.mkdir(parents=True, exist_ok=True)
        for tag, ds in [("eval_v4", "/outputs/datasets/v4/eval_v4.jsonl"), ("fresh_eval_v4", "/outputs/datasets/v4/fresh_eval_v4.jsonl")]:
            run_split(mname, cmode, ds, mdir / tag, seeds, top_p, top_k, min_p)
        gen_out = mdir / "general_check.json"
        if not gen_out.is_file():
            subprocess.run([
                sys.executable, "competition/eval/eval_general_check.py",
                "--base_url", base_url,
                "--model", mname,
                "--temperature", "1.0",
                "--top_p", str(top_p),
                "--max_tokens", "4096",
                "--extra_body", json.dumps({{"reasoning_effort": "medium"}}),
                "--output", str(gen_out),
            ], check=True, cwd="/workspace")
        if also_top_p_1 and label == also_top_p_1:
            for tag, ds in [("eval_v4_top_p1", "/outputs/datasets/v4/eval_v4.jsonl"), ("fresh_eval_v4_top_p1", "/outputs/datasets/v4/fresh_eval_v4.jsonl")]:
                run_split(mname, cmode, ds, mdir / tag, [seeds[0]], 1.0, -1, 0.0)
    print("[final_eval] COMPLETE!", flush=True)
finally:
    try:
        HfApi(token=os.environ.get("HF_TOKEN")).cancel_job(job_id=server_job_id)
        print(f"[final_eval] Canceled H200 server {{server_job_id}}", flush=True)
    except Exception as e:
        print(f"[final_eval] cancel warning: {{e}}", flush=True)
"""
        script = lhf.container_command(
            "exec", None, 1, "cpu-upgrade", ["python", "-c", client_py], f"/outputs/{overlay_key}", meta
        )
        cli_job = api.run_job(
            image="public.ecr.aws/whitecircle/halo:hopper-1.3.0",
            command=["bash", "-c", script],
            env={"HF_HOME": "/tmp/hf", "PYTHONUNBUFFERED": "1"},
            secrets={"HF_TOKEN": token},
            flavor="cpu-upgrade",
            timeout=args.timeout,
            name=f"{args.network_group}-client",
            labels={"project": "halo-competition", "method": "final-frozen-client"},
            volumes=[Volume(type="bucket", source=bucket, mount_path="/outputs")],
            network_group=args.network_group,
        )
        print(f"[final_eval] cpu-upgrade client started: {cli_job.id} ({cli_job.url})", flush=True)
        rc = lhf.follow(api, cli_job.id, lhf.hourly_price(api, "cpu-upgrade"))
    finally:
        try:
            st = api.inspect_job(job_id=srv_job.id).status.stage
            if st not in lhf.TERMINAL_STAGES:
                api.cancel_job(job_id=srv_job.id)
                print(f"[final_eval] Safety-belt canceled H200 server {srv_job.id} (was {st})", flush=True)
        except Exception as exc:
            print(f"[final_eval] WARNING checking/canceling {srv_job.id}: {exc}", flush=True)
    sys.exit(rc)


if __name__ == "__main__":
    main()
