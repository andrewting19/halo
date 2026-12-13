#!/usr/bin/env python3
"""Run real public general-capability benchmarks (GSM8K, IFEval, MMLU generative) via lm-evaluation-harness
comparing Base google/gemma-4-26B-A4B-it vs our frozen v8-ep3 LoRA adapter on one 1x H200 HF Job.

Double auto-cancel safety belt stops the H200 vLLM server on completion or error.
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
    parser.add_argument("--base-model", default="google/gemma-4-26B-A4B-it")
    parser.add_argument("--lora", default="v8-ep3=/outputs/phase2_v8/sft-v8-keepall/checkpoint-498")
    parser.add_argument("--output-dir", default="/outputs/phase2_v8/public_general_check_v3")
    parser.add_argument("--gsm8k-limit", type=int, default=200)
    parser.add_argument("--ifeval-limit", type=int, default=200)
    parser.add_argument("--mmlu-limit-per-subject", type=int, default=15)
    parser.add_argument("--num-concurrent", type=int, default=24)
    parser.add_argument("--network-group", default="halo-pub-gen")
    parser.add_argument("--timeout", default="120m")
    parser.add_argument("--bucket", default=os.environ.get("HALO_HF_BUCKET", "0xsync/halo-runs"))
    parser.add_argument("--token-env", default=os.environ.get("HALO_HF_TOKEN_ENV", "HF_TOKEN_SEHYUN"))
    args = parser.parse_args()

    token = lhf.read_secret(args.token_env)
    api = HfApi(token=token)
    bucket = args.bucket

    vllm_args = [
        "vllm",
        "serve",
        args.base_model,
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
        "--chat-template",
        "/outputs/configs/gemma4-reasoning-effort.jinja",
        "--max-model-len",
        "32768",
        "--seed",
        "0",
        "--enable-lora",
        "--max-lora-rank",
        "64",
        "--max-loras",
        "4",
        "--lora-modules",
        args.lora,
    ]

    srv_job = api.run_job(
        image="public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0",
        command=vllm_args,
        env={"HF_HOME": "/tmp/hf", "PYTHONUNBUFFERED": "1"},
        secrets={"HF_TOKEN": token},
        flavor="h200",
        timeout=args.timeout,
        name=f"{args.network_group}-vllm",
        labels={"project": "halo-competition", "method": "public-general-vllm"},
        volumes=[Volume(type="bucket", source=bucket, mount_path="/outputs")],
        network_group=args.network_group,
        network_aliases=["vllm"],
    )
    print(f"[pub_gen] H200 vLLM server started: {srv_job.id} ({srv_job.url})", flush=True)

    lora_name = args.lora.split("=", 1)[0]
    models = [("base", args.base_model), (lora_name, lora_name)]

    client_py = f"""
import glob, json, os, subprocess, sys, time, urllib.request
from pathlib import Path
from huggingface_hub import HfApi

prefix = os.environ.get("HF_NETWORK_GROUP_PREFIX", "")
base_url = f"http://{{prefix}}vllm:8000/v1"
server_job_id = {srv_job.id!r}
out_root = Path({args.output_dir!r})
out_root.mkdir(parents=True, exist_ok=True)
models = {json.dumps(models)}
gsm8k_limit = {args.gsm8k_limit!r}
ifeval_limit = {args.ifeval_limit!r}
mmlu_limit = {args.mmlu_limit_per_subject!r}
num_concurrent = {args.num_concurrent!r}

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
    raise SystemExit("vLLM timed out waiting for readiness")

def pick_mmlu_task():
    from lm_eval.tasks import TaskManager
    tm = TaskManager()
    all_t = set(tm.all_tasks)
    if "mmlu_pro" in all_t:
        return "mmlu_pro"
    raise SystemExit("mmlu_pro not found in lm_eval")

def smoke_chat(model_id):
    from openai import OpenAI
    client = OpenAI(base_url=base_url, api_key="EMPTY")
    resp = client.chat.completions.create(
        model=model_id,
        messages=[{{"role": "user", "content": "What is 17 + 25? Reply with only the number."}}],
        temperature=1.0,
        top_p=0.95,
        max_tokens=512,
    )
    msg = resp.choices[0].message
    content = (msg.content or "").strip()
    rc = getattr(msg, "reasoning_content", None) or ""
    print(f"[pub_gen] smoke {{model_id}}: content={{content!r}} reasoning_len={{len(rc)}} finish={{resp.choices[0].finish_reason}}", flush=True)
    assert "42" in content, f"Unexpected smoke content for {{model_id}}: {{content!r}}"

def find_result_json(task_dir):
    hits = sorted(Path(task_dir).rglob("results_*.json"))
    return hits[-1] if hits else None

def run_lm_eval(label, model_id, task_key, task_name, limit, max_gen_toks, num_fewshot=None):
    tdir = out_root / label / task_key
    tdir.mkdir(parents=True, exist_ok=True)
    existing = find_result_json(tdir)
    if existing:
        print(f"[pub_gen] cached {{label}}/{{task_key}} -> {{existing}}", flush=True)
        return json.loads(existing.read_text(encoding="utf-8"))
    model_args = (
        f"model={{model_id}},"
        f"base_url={{base_url}}/chat/completions,"
        f"num_concurrent={{num_concurrent}},"
        f"max_retries=5,"
        f"timeout=240,"
        f"tokenized_requests=False,"
        f"tokenizer_backend=None"
    )
    gen_kwargs_json = json.dumps({{
        "temperature": 1.0,
        "top_p": 0.95,
        "max_gen_toks": max_gen_toks,
        "until": [],
    }})
    cmd = [
        "lm_eval",
        "--model", "local-chat-completions",
        "--model_args", model_args,
        "--tasks", task_name,
        "--apply_chat_template",
        "--gen_kwargs", gen_kwargs_json,
        "--limit", str(limit),
        "--seed", "0",
        "--output_path", str(tdir),
    ]
    if num_fewshot is not None:
        cmd += ["--num_fewshot", str(num_fewshot)]
    print(f"[pub_gen] running {{label}}/{{task_key}} (task={{task_name}}, limit={{limit}}, max_gen_toks={{max_gen_toks}}, fewshot={{num_fewshot}})...", flush=True)
    t0 = time.time()
    env = dict(os.environ)
    env["OPENAI_API_KEY"] = "EMPTY"
    subprocess.run(cmd, check=True, env=env)
    rf = find_result_json(tdir)
    assert rf is not None, f"No results_*.json produced under {{tdir}}"
    data = json.loads(rf.read_text(encoding="utf-8"))
    print(f"[pub_gen] done {{label}}/{{task_key}} in {{time.time()-t0:.1f}}s -> {{data.get('results', {{}}).get(task_name)}}", flush=True)
    return data

try:
    t_start = time.time()
    import nltk
    nltk.download("punkt_tab", quiet=True)
    nltk.download("punkt", quiet=True)
    mmlu_task = pick_mmlu_task()
    print(f"[pub_gen] Selected MMLU task: {{mmlu_task}}", flush=True)

    served = wait_ready()
    print(f"[pub_gen] vLLM ready in {{time.time()-t_start:.1f}}s! Served: {{served}}", flush=True)
    for label, mid in models:
        assert mid in served, f"{{mid!r}} not in {{served}}"
        smoke_chat(mid)

    # Fail-fast smoke test on gsm8k (2) + mmlu_pro_biology (4, 0-shot)
    run_lm_eval("_smoke", models[1][1], "gsm8k_2", "gsm8k", 2, 6144)
    sm_mmlu = run_lm_eval("_smoke", models[1][1], "mmlu_pro_bio_4", "mmlu_pro_biology", 4, 6144, num_fewshot=0)
    sm_res = sm_mmlu.get("results", {{}}).get("mmlu_pro_biology") or {{}}
    print(f"[pub_gen] MMLU-Pro smoke result: {{sm_res}}", flush=True)
    assert any((isinstance(v, (int, float)) and v >= 0.5) for k, v in sm_res.items() if "stderr" not in k and "sample" not in k), f"MMLU-Pro smoke too low: {{sm_res}}"

    summary = {{
        "mmlu_task": mmlu_task,
        "limits": {{"gsm8k": gsm8k_limit, "ifeval": ifeval_limit, "mmlu_pro_per_domain": mmlu_limit}},
        "sampling": {{"temperature": 1.0, "top_p": 0.95, "max_gen_toks": 6144, "until": [], "thinking": True, "reasoning_parser": "gemma4"}},
        "models": {{}},
    }}
    tasks = [
        ("gsm8k", "gsm8k", gsm8k_limit, 6144, None),
        ("ifeval", "ifeval", ifeval_limit, 6144, None),
        ("mmlu_pro", mmlu_task, mmlu_limit, 6144, 0),
    ]
    for label, mid in models:
        summary["models"][label] = {{"model_id": mid, "results": {{}}}}
        for tkey, tname, lim, max_tok, fs in tasks:
            res = run_lm_eval(label, mid, tkey, tname, lim, max_tok, num_fewshot=fs)
            summary["models"][label]["results"][tkey] = res.get("results", {{}}).get(tname) or res.get("groups", {{}}).get(tname) or res.get("results", {{}})

    (out_root / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("[pub_gen] FINAL SUMMARY:", json.dumps(summary, indent=2), flush=True)
    print(f"[pub_gen] COMPLETE in {{(time.time()-t_start)/60.0:.1f}} min!", flush=True)
finally:
    try:
        HfApi(token=os.environ.get("HF_TOKEN")).cancel_job(job_id=server_job_id)
        print(f"[pub_gen] Canceled H200 server {{server_job_id}}", flush=True)
    except Exception as e:
        print(f"[pub_gen] cancel warning: {{e}}", flush=True)
"""

    client_b64 = base64.b64encode(client_py.encode("utf-8")).decode("ascii")
    client_cmd = [
        "bash",
        "-lc",
        (
            'pip install -q "lm-eval[api,ifeval]" huggingface_hub openai nltk langdetect immutabledict absl-py && '
            f'python3 -c \'import base64; exec(base64.b64decode({json.dumps(client_b64)}))\''
        ),
    ]

    rc = 1
    try:
        cli_job = api.run_job(
            image="python:3.11-bookworm",
            command=client_cmd,
            env={"HF_HOME": "/tmp/hf", "PYTHONUNBUFFERED": "1"},
            secrets={"HF_TOKEN": token},
            flavor="cpu-upgrade",
            timeout=args.timeout,
            name=f"{args.network_group}-client",
            labels={"project": "halo-competition", "method": "public-general-client"},
            volumes=[Volume(type="bucket", source=bucket, mount_path="/outputs")],
            network_group=args.network_group,
        )
        print(f"[pub_gen] cpu-upgrade client started: {cli_job.id} ({cli_job.url})", flush=True)
        rc = lhf.follow(api, cli_job.id, lhf.hourly_price(api, "cpu-upgrade"))
    finally:
        try:
            st = api.inspect_job(job_id=srv_job.id).status.stage
            if st not in lhf.TERMINAL_STAGES:
                api.cancel_job(job_id=srv_job.id)
                print(f"[pub_gen] Safety-belt canceled H200 server {srv_job.id} (was {st})", flush=True)
        except Exception as exc:
            print(f"[pub_gen] WARNING checking/canceling {srv_job.id}: {exc}", flush=True)
    sys.exit(rc)


if __name__ == "__main__":
    main()
