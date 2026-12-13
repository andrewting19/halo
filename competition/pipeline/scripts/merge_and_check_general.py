#!/usr/bin/env python
"""Merge winning SFT LoRA adapter (--streaming), verify merged checkpoint loads in vLLM,
and run eval_general_check.py at Gemma 4's official sampling parameters (temperature=1.0, top_p=0.95).
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
import urllib.request
from pathlib import Path


def wait_ready(url: str, proc: subprocess.Popen, timeout: float = 600.0) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        if proc.poll() is not None:
            raise SystemExit(f"vLLM exited early with code {proc.returncode}")
        try:
            with urllib.request.urlopen(f"{url}/models", timeout=5) as r:
                if r.status == 200:
                    return
        except OSError:
            time.sleep(5)
    raise SystemExit("vLLM timed out")


def main() -> None:
    adapter_dir = sys.argv[1]
    merged_dir = sys.argv[2]
    gen_out = Path(sys.argv[3])
    gen_out.parent.mkdir(parents=True, exist_ok=True)

    print(f"[merge] merging {adapter_dir} -> {merged_dir} (--streaming)...", flush=True)
    subprocess.run(
        [
            sys.executable,
            "scripts/after_training/merge_peft_adapters.py",
            "--adapter_dir",
            adapter_dir,
            "--output_dir",
            merged_dir,
            "--streaming",
        ],
        check=True,
        cwd="/workspace",
    )
    print("[merge] DONE! Starting vLLM on merged checkpoint to verify load + general check...", flush=True)

    cmd = [
        "vllm",
        "serve",
        merged_dir,
        "--port",
        "8000",
        "--served-model-name",
        "cand1-ep2-merged",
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
        "/workspace/jinja-templates/gemma4/gemma4-reasoning-effort.jinja",
        "--max-model-len",
        "49152",
        "--seed",
        "0",
    ]
    proc = subprocess.Popen(cmd, cwd="/")
    try:
        wait_ready("http://localhost:8000/v1", proc)
        subprocess.run(
            [
                sys.executable,
                "competition/eval/eval_general_check.py",
                "--base_url",
                "http://localhost:8000/v1",
                "--model",
                "cand1-ep2-merged",
                "--temperature",
                "1.0",
                "--top_p",
                "0.95",
                "--max_tokens",
                "4096",
                "--extra_body",
                json.dumps({"reasoning_effort": "medium"}),
                "--output",
                str(gen_out),
            ],
            check=True,
            cwd="/workspace",
        )
        data = json.loads(gen_out.read_text(encoding="utf-8"))
        print("[merge] GENERAL CHECK (T=1.0, top_p=0.95, medium):", json.dumps(data["accuracy"], indent=2), flush=True)
        print(f"[merge] length_capped={data['length_capped_items']} mean_tokens={data['mean_completion_tokens']}", flush=True)
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=60)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=20)


if __name__ == "__main__":
    main()
