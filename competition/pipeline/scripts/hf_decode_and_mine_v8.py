#!/usr/bin/env python3
"""Stage 1: Decode probe (top_k=64, top_p=0.90, min_p=0.05) on val_ood_v6 + val_unseen_gate_v5 (2 seeds).
Stage 2: Student failure mining on 600 fresh disjoint train rows (2 seeds) using the winning decode settings.

Runs on cheap HF `cpu-upgrade` ($0.03/hr) talking to ONE `h200` vLLM server (`v7b-ep3`).
Unconditionally cancels `--server-job-id` on exit or error.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
import hf_eval_v7_gate as gate  # noqa: E402


def run_cell(
    *,
    base_url: str,
    model_name: str,
    dataset_path: Path,
    seeds: list[int],
    out_dir: Path,
    temperature: float,
    top_p: float,
    top_k: int,
    min_p: float,
    max_workers: int,
) -> dict[str, Any]:
    missing = [s for s in seeds if not (out_dir / f"seed{s}" / "metrics.json").is_file()]
    if missing:
        cmd = [
            sys.executable,
            "competition/eval/eval_audit.py",
            "--dataset",
            str(dataset_path),
            "--base_url",
            base_url,
            "--model",
            model_name,
            "--seeds",
            *[str(s) for s in missing],
            "--max_workers",
            str(max_workers),
            "--training_config",
            "competition/configs/gemma4-26b-a4b-audit-env-grpo-control-lora.yaml",
            "--temperature",
            str(temperature),
            "--top_p",
            str(top_p),
            "--top_k",
            str(top_k),
            "--min_p",
            str(min_p),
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
        print(f"[dm_v8] running {dataset_path.name} seeds={missing} top_p={top_p} top_k={top_k} min_p={min_p}", flush=True)
        subprocess.run(cmd, check=True, cwd="/workspace")
    per_seed = {}
    for s in seeds:
        per_seed[f"seed{s}"] = {
            **gate.analyze_audit_run(dataset_path, out_dir / f"seed{s}" / "trajectories.jsonl"),
            "official_metrics": json.loads((out_dir / f"seed{s}" / "metrics.json").read_text(encoding="utf-8")),
        }
    return per_seed


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--vllm-alias", default="vllm")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--server-job-id", default="")
    parser.add_argument("--model", default="v7b-ep3")
    parser.add_argument("--output-dir", type=Path, default=Path("/outputs/phase2_v8/decode_and_mine"))
    parser.add_argument("--val-ood", type=Path, default=Path("/outputs/datasets/v6/val_ood_v6.jsonl"))
    parser.add_argument("--val-unseen", type=Path, default=Path("/outputs/datasets/v5/val_unseen_gate_v5.jsonl"))
    parser.add_argument("--mine-pool", type=Path, default=Path("/outputs/datasets/v8/mine_pool_v8.jsonl"))
    parser.add_argument("--max-workers", type=int, default=32)
    args = parser.parse_args()

    prefix = os.environ.get("HF_NETWORK_GROUP_PREFIX", "")
    base_url = f"http://{prefix}{args.vllm_alias}:{args.port}/v1"
    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary_path = args.output_dir / "decode_and_mine_summary.json"

    cells = [
        ("p095_k64", 0.95, 64, 0.0),
        ("p090_k64", 0.90, 64, 0.0),
        ("p100_mp005", 1.00, -1, 0.05),
        ("p095_k64_mp005", 0.95, 64, 0.05),
    ]
    report: dict[str, Any] = {"model": args.model, "decode_probe": {}, "mining": {}}

    try:
        served = gate.wait_for_server(base_url)
        print(f"[dm_v8] vLLM ready! Served: {served}", flush=True)
        assert args.model in served, f"{args.model} not in {served}"

        # Baseline reference from 3-seed gate_v7 (p095, k=-1, min_p=0.0): ood=0.8931, unseen=0.8220, pooled110=0.8672
        best_cell = ("p095_koff_ref", 0.95, -1, 0.0)
        best_pooled110 = (70 * 0.8931 + 40 * 0.8220) / 110.0

        for cname, tp, tk, mp in cells:
            c_dir = args.output_dir / "decode_probe" / cname
            t0 = time.time()
            vo = run_cell(
                base_url=base_url, model_name=args.model, dataset_path=args.val_ood, seeds=[0, 1],
                out_dir=c_dir / "val_ood_v6", temperature=1.0, top_p=tp, top_k=tk, min_p=mp, max_workers=args.max_workers,
            )
            vu = run_cell(
                base_url=base_url, model_name=args.model, dataset_path=args.val_unseen, seeds=[0, 1],
                out_dir=c_dir / "val_unseen_v5", temperature=1.0, top_p=tp, top_k=tk, min_p=mp, max_workers=args.max_workers,
            )
            ood_m = statistics.fmean(vo[f"seed{s}"]["all"]["mean_score"] for s in (0, 1))
            uns_m = statistics.fmean(vu[f"seed{s}"]["all"]["mean_score"] for s in (0, 1))
            pooled110 = round((70 * ood_m + 40 * uns_m) / 110.0, 4)
            loop_max = max(
                vo["seed0"]["all"]["loop_rate"], vo["seed1"]["all"]["loop_rate"],
                vu["seed0"]["all"]["loop_rate"], vu["seed1"]["all"]["loop_rate"],
            )
            ood_fp_sum = sum(int(vo[f"seed{s}"]["all"]["clean_fp"].split("/")[0]) for s in (0, 1))
            report["decode_probe"][cname] = {
                "top_p": tp, "top_k": tk, "min_p": mp,
                "val_ood_v6_mean": round(ood_m, 4),
                "val_unseen_v5_mean": round(uns_m, 4),
                "pooled_110": pooled110,
                "ood_fp_2seed": f"{ood_fp_sum}/70",
                "max_loop_rate": round(loop_max, 4),
                "elapsed_s": round(time.time() - t0, 1),
                "val_ood_v6": vo,
                "val_unseen_v5": vu,
            }
            summary_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
            print(
                f"[dm_v8] CELL {cname}: ood={ood_m:.4f} unseen={uns_m:.4f} pooled110={pooled110:.4f} "
                f"ood_fp={ood_fp_sum}/70 max_loop={loop_max:.3f} ({round(time.time()-t0, 1)}s)",
                flush=True,
            )
            if loop_max <= 0.05 and ood_fp_sum <= 2 and pooled110 > best_pooled110:
                best_pooled110 = pooled110
                best_cell = (cname, tp, tk, mp)

        report["selected_decode"] = {
            "name": best_cell[0], "top_p": best_cell[1], "top_k": best_cell[2], "min_p": best_cell[3],
            "pooled_110": round(best_pooled110, 4),
        }
        summary_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"[dm_v8] SELECTED DECODE: {report['selected_decode']}", flush=True)

        # Stage 2: Mine failures on 600 fresh disjoint train rows (2 seeds)
        t_m = time.time()
        m_dir = args.output_dir / "mine_v7b"
        mine_res = run_cell(
            base_url=base_url,
            model_name=args.model,
            dataset_path=args.mine_pool,
            seeds=[0, 1],
            out_dir=m_dir,
            temperature=1.0,
            top_p=best_cell[1],
            top_k=best_cell[2],
            min_p=best_cell[3],
            max_workers=args.max_workers,
        )
        report["mining"] = {
            "dataset": str(args.mine_pool),
            "elapsed_s": round(time.time() - t_m, 1),
            "seed0_all": mine_res["seed0"]["all"],
            "seed1_all": mine_res["seed1"]["all"],
        }
        summary_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"[dm_v8] MINING COMPLETE in {report['mining']['elapsed_s']}s!", flush=True)
    finally:
        gate.cancel_server(args.server_job_id)


if __name__ == "__main__":
    main()
