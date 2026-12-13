#!/usr/bin/env python
"""Single-server Step 1 diagnostic sweep on Modal 1x B200 (~$2.50 total).

Measures under the EXACT unified RL rollout contract
(`competition/configs/gemma4-26b-a4b-audit-env-grpo-control-lora.yaml`:
max_tokens=8192, max_answer_tokens=2048, max_thinking_tokens=6144,
reasoning_end_token=<channel|>, max_episode_tokens=32768, max_turns=16,
max_length_cutoff_recoveries=2, reasoning_effort=medium):

1. Base 26B on unseen 9th archetype val_ood_v6.jsonl: carry_reasoning OFF vs ON
2. Cand 1 Ep 2 on val_gate_v4.jsonl & val_ood_v6.jsonl:
   - T=1.0, top_p=1.0, carry=OFF (unified contract baseline)
   - T=1.0, top_p=1.0, carry=ON  (carried-reasoning check)
   - T=0.7, top_p=0.95, carry=OFF (decoding sweep)
   - T=0.5, top_p=0.95, carry=OFF (decoding sweep)
3. Base 26B on val_unseen_gate_v5.jsonl (fixed is_unseen_family=True) + Cand 1 Ep 2 on val_unseen_gate_v5.jsonl
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gate3_eval_runner import analyze_audit_run, wait_for_server  # noqa: E402


def run_eval_cell(
    *,
    base_url: str,
    model_name: str,
    dataset: Path,
    out_dir: Path,
    training_config: str,
    temperature: float,
    top_p: float,
    carry_reasoning: bool,
    max_workers: int,
    seed: int = 0,
) -> dict[str, Any]:
    seed_dir = out_dir / f"seed{seed}"
    if not (seed_dir / "metrics.json").is_file():
        cmd = [
            sys.executable,
            "competition/eval/eval_audit.py",
            "--dataset",
            str(dataset),
            "--base_url",
            base_url,
            "--model",
            model_name,
            "--seeds",
            str(seed),
            "--max_workers",
            str(max_workers),
            "--training_config",
            training_config,
            "--temperature",
            str(temperature),
            "--top_p",
            str(top_p),
            "--max_turns",
            "16",
            "--env_kwargs",
            json.dumps({"max_tool_calls_per_turn": 12}),
            "--reasoning_effort",
            "medium",
            "--save_reasoning",
            "--output_dir",
            str(out_dir),
        ]
        if carry_reasoning:
            cmd.append("--carry_reasoning")
        print(f"[diag_v6] running {out_dir.name} ({model_name}, T={temperature}, p={top_p}, carry={carry_reasoning})...", flush=True)
        subprocess.run(cmd, check=True, cwd="/workspace")
    else:
        print(f"[diag_v6] reusing cached {out_dir.name}", flush=True)
    return {
        **analyze_audit_run(dataset, seed_dir / "trajectories.jsonl"),
        "official_metrics": json.loads((seed_dir / "metrics.json").read_text(encoding="utf-8")),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-model", default="google/gemma-4-26B-A4B-it")
    parser.add_argument("--cand1-adapter", required=True)
    parser.add_argument("--val-gate", type=Path, required=True)
    parser.add_argument("--val-ood", type=Path, required=True)
    parser.add_argument("--val-unseen", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--training-config", default="competition/configs/gemma4-26b-a4b-audit-env-grpo-control-lora.yaml")
    parser.add_argument("--max-workers", type=int, default=32)
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        "vllm",
        "serve",
        args.base_model,
        "--port",
        str(args.port),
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
        "--enable-lora",
        "--max-lora-rank",
        "64",
        "--lora-modules",
        f"cand1_ep2={args.cand1_adapter}",
    ]
    print("[diag_v6] starting vLLM: " + " ".join(cmd), flush=True)
    vllm_proc = subprocess.Popen(cmd, cwd="/")
    base_url = f"http://localhost:{args.port}/v1"

    cells = [
        # (cell_name, model, dataset, T, top_p, carry)
        ("base_val_ood_T10_carry0", args.base_model, args.val_ood, 1.0, 1.0, False),
        ("base_val_ood_T10_carry1", args.base_model, args.val_ood, 1.0, 1.0, True),
        ("base_val_unseen_T10_carry0", args.base_model, args.val_unseen, 1.0, 1.0, False),
        ("cand1_val_ood_T10_carry0", "cand1_ep2", args.val_ood, 1.0, 1.0, False),
        ("cand1_val_ood_T10_carry1", "cand1_ep2", args.val_ood, 1.0, 1.0, True),
        ("cand1_val_ood_T07_carry0", "cand1_ep2", args.val_ood, 0.7, 0.95, False),
        ("cand1_val_ood_T05_carry0", "cand1_ep2", args.val_ood, 0.5, 0.95, False),
        ("cand1_val_unseen_T10_carry0", "cand1_ep2", args.val_unseen, 1.0, 1.0, False),
        ("cand1_val_gate_T10_carry0", "cand1_ep2", args.val_gate, 1.0, 1.0, False),
        ("cand1_val_gate_T10_carry1", "cand1_ep2", args.val_gate, 1.0, 1.0, True),
        ("cand1_val_gate_T07_carry0", "cand1_ep2", args.val_gate, 0.7, 0.95, False),
        ("cand1_val_gate_T05_carry0", "cand1_ep2", args.val_gate, 0.5, 0.95, False),
    ]

    summary: dict[str, Any] = {"training_config": args.training_config, "cells": {}}
    try:
        wait_for_server(base_url, vllm_proc)
        print("[diag_v6] vLLM ready!", flush=True)
        for name, model, ds_path, temp, top_p, carry in cells:
            res = run_eval_cell(
                base_url=base_url,
                model_name=model,
                dataset=ds_path,
                out_dir=args.output_dir / name,
                training_config=args.training_config,
                temperature=temp,
                top_p=top_p,
                carry_reasoning=carry,
                max_workers=args.max_workers,
            )
            summary["cells"][name] = res
            (args.output_dir / "diag_v6_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
            try:
                import modal

                modal.Volume.from_name("halo-runs", version=2).commit()
            except Exception:
                pass
            top = res.get("non_walk_forward") or res["all"]
            print(
                f"[diag_v6] {name}: score={top['mean_score']} raw={top['raw_score']} "
                f"bal_acc={top['balanced_accuracy']} flawed_solved={top['flawed_solved']} "
                f"clean_fp={top['clean_fp']} valid={top['valid_rate']} toks={top['mean_tokens']}",
                flush=True,
            )
    finally:
        vllm_proc.terminate()
        try:
            vllm_proc.wait(timeout=60)
        except subprocess.TimeoutExpired:
            vllm_proc.kill()
            vllm_proc.wait(timeout=20)


if __name__ == "__main__":
    main()
