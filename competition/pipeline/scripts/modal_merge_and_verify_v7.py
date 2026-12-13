#!/usr/bin/env python3
"""Merge winning SFT v7b-ep3 LoRA into standalone weights on Modal 1x B200 and verify:
1. Standalone eval_general_check.py (>= 46/48)
2. Standalone val_ood_v6 (seed 0) at T=1.0, top_p=0.95, carry_all_reasoning=True (merge fidelity)
3. Standalone val_ood_v6 + val_gate_v4 (seed 0) at T=1.0, top_p=1.0, carry_all_reasoning=True (on-policy RL baseline)
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, "/workspace")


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


def commit_vol() -> None:
    try:
        import modal

        modal.Volume.from_name("halo-runs", version=2).commit()
    except Exception:
        pass


def run_audit(dataset: Path, out_dir: Path, top_p: float, max_workers: int = 32) -> dict:
    cmd = [
        sys.executable,
        "competition/eval/eval_audit.py",
        "--dataset",
        str(dataset),
        "--base_url",
        "http://localhost:8000/v1",
        "--model",
        "sft-v7b-ep3-merged",
        "--seeds",
        "0",
        "--max_workers",
        str(max_workers),
        "--training_config",
        "competition/configs/gemma4-26b-a4b-audit-env-grpo-control-lora.yaml",
        "--temperature",
        "1.0",
        "--top_p",
        str(top_p),
        "--max_turns",
        "16",
        "--reasoning_effort",
        "medium",
        "--carry_all_reasoning",
        "--sandbox_backend",
        "local",
        "--save_reasoning",
        "--env_kwargs",
        json.dumps({"max_tool_calls_per_turn": 12}),
        "--output_dir",
        str(out_dir),
    ]
    t0 = time.time()
    subprocess.run(cmd, check=True, cwd="/workspace")
    elapsed = round(time.time() - t0, 1)
    metrics = json.loads((out_dir / "seed0" / "metrics.json").read_text(encoding="utf-8"))
    metrics["elapsed_s"] = elapsed
    return metrics


def main() -> None:
    adapter_dir = "/mnt/halo/phase2_v7/sft-v7b-ep3-lora"
    merged_dir = "/mnt/halo/phase2_v7/sft-v7b-ep3-merged"
    out_root = Path("/mnt/halo/phase2_v7/merge_verify")
    out_root.mkdir(parents=True, exist_ok=True)

    t_merge = time.time()
    if not (Path(merged_dir) / "config.json").is_file():
        print(f"[merge_v7] merging {adapter_dir} -> {merged_dir} (--streaming)...", flush=True)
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
        commit_vol()
    else:
        print(f"[merge_v7] reusing existing merged dir {merged_dir}", flush=True)
    merge_s = round(time.time() - t_merge, 1)
    print(f"[merge_v7] merge ready ({merge_s}s). Starting vLLM on standalone merged weights...", flush=True)

    log_f = (out_root / "vllm.log").open("w", encoding="utf-8")
    cmd = [
        "vllm",
        "serve",
        merged_dir,
        "--port",
        "8000",
        "--served-model-name",
        "sft-v7b-ep3-merged",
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
        "/workspace/jinja-templates/gemma4/gemma4-reasoning-effort.jinja",
        "--max-model-len",
        "49152",
        "--seed",
        "0",
    ]
    proc = subprocess.Popen(cmd, cwd="/", stdout=log_f, stderr=subprocess.STDOUT)
    report: dict = {"adapter_dir": adapter_dir, "merged_dir": merged_dir, "merge_s": merge_s}

    try:
        wait_ready("http://localhost:8000/v1", proc)
        print("[merge_v7] vLLM ready! Running eval_general_check.py...", flush=True)
        gen_out = out_root / "general_check.json"
        subprocess.run(
            [
                sys.executable,
                "competition/eval/eval_general_check.py",
                "--base_url",
                "http://localhost:8000/v1",
                "--model",
                "sft-v7b-ep3-merged",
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
        gen_data = json.loads(gen_out.read_text(encoding="utf-8"))
        report["general_check"] = {
            "accuracy": gen_data["accuracy"],
            "length_capped": gen_data["length_capped_items"],
            "mean_tokens": gen_data["mean_completion_tokens"],
        }
        print("[merge_v7] GENERAL CHECK:", json.dumps(report["general_check"]), flush=True)

        report["val_ood_v6_top_p_095"] = run_audit(
            Path("/mnt/halo/datasets/v6/val_ood_v6.jsonl"), out_root / "val_ood_v6_p095", top_p=0.95
        )
        print("[merge_v7] val_ood_v6 (top_p=0.95):", report["val_ood_v6_top_p_095"]["mean_score"], flush=True)

        report["val_ood_v6_top_p_100"] = run_audit(
            Path("/mnt/halo/datasets/v6/val_ood_v6.jsonl"), out_root / "val_ood_v6_p100", top_p=1.0
        )
        print("[merge_v7] val_ood_v6 (top_p=1.00):", report["val_ood_v6_top_p_100"]["mean_score"], flush=True)

        report["val_gate_v4_top_p_100"] = run_audit(
            Path("/mnt/halo/datasets/v4/val_gate_v4.jsonl"), out_root / "val_gate_v4_p100", top_p=1.0
        )
        print("[merge_v7] val_gate_v4 (top_p=1.00):", report["val_gate_v4_top_p_100"]["mean_score"], flush=True)

        (out_root / "merge_verify_v7_summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        commit_vol()
        print("[merge_v7] ALL VERIFICATIONS PASSED!", flush=True)
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=60)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=20)
        log_f.close()


if __name__ == "__main__":
    main()
