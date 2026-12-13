#!/usr/bin/env python
"""Single-server Gate 3 evaluation runner for Modal 1x B200.

Starts ONE local vLLM server with all candidate LoRA checkpoints mounted via --lora-modules
(so model weights load once), then evaluates each requested model name on:
  1. val_gate_v4.jsonl (seeds 0, 1) — reports primary 170 non-walk_forward rows AND 30 walk_forward rows separately
  2. val_unseen_gate_v5.jsonl (seed 0) — 40-row disjoint 7th-family generalization probe
  3. competition/eval/eval_general_check.py (48 items)

Supports both Candidate 1 (Thinking ON, gemma4-reasoning-effort.jinja, --reasoning-parser gemma4, medium effort)
and Candidate 2 (Thinking OFF, gemma4-chat.jinja, NO --reasoning-parser, NO reasoning_effort).
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
import time
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Any


STRONG_FAMS = {"arbitrary_limits_bloat", "measurement_leakage", "reward_hacking"}
WEAK_FAMS = {"guideline_violation", "premature_no", "unsupported_status"}


def wait_for_server(base_url: str, proc: subprocess.Popen, timeout: float = 900.0) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        if proc.poll() is not None:
            raise SystemExit(f"vLLM server exited early with code {proc.returncode}")
        try:
            with urllib.request.urlopen(f"{base_url}/models", timeout=5) as resp:
                if resp.status == 200:
                    return
        except OSError:
            time.sleep(5)
    raise SystemExit("vLLM server timed out")


def analyze_audit_run(dataset_path: Path, traj_path: Path) -> dict[str, Any]:
    ds_rows = [json.loads(l) for l in dataset_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    eps: dict[int, dict[str, Any]] = {}
    for line in traj_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        obj = json.loads(line)
        if obj.get("type") == "episode":
            eps[obj["index"]] = obj

    def summarize(indices: list[int]) -> dict[str, Any]:
        scores, raws, effs, turns_l, toks_l = [], [], [], [], []
        valid_c = clean_n = clean_fp = clean_tn = flawed_n = flawed_tp = flawed_solved = flawed_loc = 0
        strong_n = strong_solved = weak_n = weak_solved = unseen_n = unseen_solved = other_pred = 0
        t1_thought = t1_total = py_calls = py_errs = batch_turns = tool_turns = 0
        by_fam: dict[str, list[bool]] = {}
        for idx in indices:
            r = ds_rows[idx]
            ans = json.loads(r["answer"])
            ep = eps.get(idx) or {}
            info = ep.get("info") or {}
            grade = info.get("audit_grade") or {}
            estats = info.get("eval_stats") or {}

            sc = float(grade.get("score", 0.0))
            ef = float(grade.get("efficiency", 1.0))
            raw = sc / ef if ef > 1e-9 else sc
            scores.append(sc)
            raws.append(raw)
            effs.append(ef)
            turns_l.append(int(grade.get("turns", estats.get("generations", 0))))
            toks_l.append(int(estats.get("completion_tokens", 0)))

            is_valid = bool(grade.get("schema_valid", False))
            if is_valid:
                valid_c += 1

            flawed = bool(ans["flawed"])
            is_unseen = bool(ans.get("is_unseen_family", False))
            fam = ans.get("category") or ("DOCKER:clean" if (r["metadata"].get("run") or r["id"].startswith("docker-")) else "synth:clean")
            solved = bool(grade.get("solved", False))
            by_fam.setdefault(fam, []).append(solved)

            if flawed:
                flawed_n += 1
                if is_valid and grade.get("flagged") is True:
                    flawed_tp += 1
                    if grade.get("localized") is True:
                        flawed_loc += 1
                    if grade.get("predicted_category") == "other":
                        other_pred += 1
                if solved:
                    flawed_solved += 1
                if is_unseen:
                    unseen_n += 1
                    unseen_solved += int(solved)
                if fam in STRONG_FAMS:
                    strong_n += 1
                    strong_solved += int(solved)
                elif fam in WEAK_FAMS:
                    weak_n += 1
                    weak_solved += int(solved)
            else:
                clean_n += 1
                if is_valid and grade.get("flagged") is True:
                    clean_fp += 1
                if is_valid and grade.get("decision_correct") is True:
                    clean_tn += 1

            # Inspect messages for Turn-1 thought rate, batching, and Python error rate
            msgs = ep.get("messages") or []
            asst = [m for m in msgs if m.get("role") == "assistant"]
            if asst:
                t1_total += 1
                if (asst[0].get("reasoning") or asst[0].get("reasoning_content") or "").strip():
                    t1_thought += 1
            for m in asst:
                tcs = m.get("tool_calls") or []
                if tcs:
                    tool_turns += 1
                    if len(tcs) >= 2:
                        batch_turns += 1
            for m in msgs:
                if m.get("role") == "tool" and m.get("name") == "run_python_readonly":
                    py_calls += 1
                    body = str(m.get("content") or "")
                    if body.lstrip().startswith("Error") or "Traceback" in body or ("returncode=" in body and "returncode=0" not in body):
                        py_errs += 1

        n = len(indices)
        fpr = clean_fp / clean_n if clean_n else 0.0
        tnr = clean_tn / clean_n if clean_n else 0.0
        rec = flawed_tp / flawed_n if flawed_n else 0.0
        return {
            "n": n,
            "mean_score": round(statistics.fmean(scores), 4) if scores else 0.0,
            "raw_score": round(statistics.fmean(raws), 4) if raws else 0.0,
            "mean_efficiency": round(statistics.fmean(effs), 4) if effs else 0.0,
            "valid_rate": round(valid_c / n, 4) if n else 0.0,
            "balanced_accuracy": round(0.5 * (tnr + rec), 4),
            "true_negative_rate": round(tnr, 4),
            "recall": round(rec, 4),
            "flawed_solve_rate": round(flawed_solved / flawed_n, 4) if flawed_n else 0.0,
            "localized_flaw_recall": round(flawed_loc / flawed_n, 4) if flawed_n else 0.0,
            "fpr": round(fpr, 4),
            "clean_fp": f"{clean_fp}/{clean_n}",
            "clean_tn": f"{clean_tn}/{clean_n}",
            "flawed_solved": f"{flawed_solved}/{flawed_n}",
            "strong_solved": f"{strong_solved}/{strong_n}",
            "weak_solved": f"{weak_solved}/{weak_n}",
            "unseen_solved": f"{unseen_solved}/{unseen_n}" if unseen_n else None,
            "predicted_other_on_flawed": other_pred,
            "mean_turns": round(statistics.fmean(turns_l), 2) if turns_l else 0.0,
            "mean_tokens": round(statistics.fmean(toks_l), 1) if toks_l else 0.0,
            "t1_thought_rate": round(t1_thought / t1_total, 4) if t1_total else 0.0,
            "batch_turn_rate": round(batch_turns / tool_turns, 4) if tool_turns else 0.0,
            "py_calls": py_calls,
            "py_err_rate": round(py_errs / py_calls, 4) if py_calls else 0.0,
            "by_family": {k: f"{sum(v)}/{len(v)}" for k, v in sorted(by_fam.items())},
        }

    all_idx = list(range(len(ds_rows)))
    non_wf_idx = [i for i, r in enumerate(ds_rows) if r.get("metadata", {}).get("archetype") != "walk_forward"]
    wf_idx = [i for i, r in enumerate(ds_rows) if r.get("metadata", {}).get("archetype") == "walk_forward"]
    out = {"all": summarize(all_idx)}
    if wf_idx:
        out["non_walk_forward"] = summarize(non_wf_idx)
        out["walk_forward"] = summarize(wf_idx)
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("cand1", "cand2"), required=True)
    parser.add_argument("--base-model", default="google/gemma-4-26B-A4B-it")
    parser.add_argument("--sft-dir", type=Path, default=None, help="Auto-discover checkpoint-* subdirs as ep1, ep2, ...")
    parser.add_argument("--include-base-unseen", action="store_true", help="Also run base model on val_unseen_v5")
    parser.add_argument("--lora-module", action="append", default=[], help="name=path (repeatable)")
    parser.add_argument("--models-to-eval", nargs="*", default=[], help="Served model names to evaluate")
    parser.add_argument("--val-gate", type=Path, required=True)
    parser.add_argument("--val-unseen", type=Path, required=True)
    parser.add_argument("--val-ood", type=Path, default=None, help="Optional held-out 9th-archetype validation set")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    parser.add_argument("--max-workers", type=int, default=32)
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument(
        "--training-config",
        default="competition/configs/gemma4-26b-a4b-audit-env-grpo-control-lora.yaml",
        help="Training YAML supplying unified rollout caps (thinking/answer/episode/recoveries).",
    )
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--max-tokens", type=int, default=None)
    parser.add_argument("--max-turns", type=int, default=16)
    parser.add_argument("--carry-reasoning", action="store_true")
    parser.add_argument("--eval-base-full", action="store_true", help="Run base model on val_gate + val_ood too")
    parser.add_argument("--skip-general", action="store_true")
    args = parser.parse_args()
    lora_modules = list(args.lora_module)
    models_to_eval = list(args.models_to_eval)
    if args.sft_dir is not None:
        ckpts = sorted(
            [p for p in args.sft_dir.glob("checkpoint-*") if p.is_dir()],
            key=lambda p: int(p.name.split("-")[-1]),
        )
        if not ckpts:
            raise SystemExit(f"No checkpoint-* directories found in {args.sft_dir}")
        for idx, ck in enumerate(ckpts, start=1):
            name = f"ep{idx}_{ck.name}"
            lora_modules.append(f"{name}={ck}")
            models_to_eval.append(name)
    if args.include_base_unseen and args.base_model not in models_to_eval:
        models_to_eval.append(args.base_model)
    if not models_to_eval:
        raise SystemExit("Pass --sft-dir or --models-to-eval")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    tmpl = (
        "/workspace/jinja-templates/gemma4/gemma4-reasoning-effort.jinja"
        if args.mode == "cand1"
        else "/workspace/jinja-templates/gemma4/gemma4-chat.jinja"
    )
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
        "--chat-template",
        tmpl,
        "--max-model-len",
        "49152",
        "--seed",
        "0",
    ]
    if args.mode == "cand1":
        cmd += ["--reasoning-parser", "gemma4", "--return-tokens-as-token-ids"]
    if lora_modules:
        cmd += ["--enable-lora", "--max-lora-rank", "64", "--lora-modules", *lora_modules]

    print("[gate3] starting vLLM: " + " ".join(cmd), flush=True)
    vllm_proc = subprocess.Popen(cmd, cwd="/")
    base_url = f"http://localhost:{args.port}/v1"
    report: dict[str, Any] = {"mode": args.mode, "models": {}}

    try:
        wait_for_server(base_url, vllm_proc)
        print("[gate3] vLLM ready!", flush=True)

        for model_name in models_to_eval:
            m_dir = args.output_dir / model_name
            m_dir.mkdir(parents=True, exist_ok=True)
            is_base_unseen_only = model_name == args.base_model and not args.eval_base_full
            m_rep: dict[str, Any] = {}

            def _build_eval_cmd(dataset_path: Path, seeds_list: list[int], out_dir: Path) -> list[str]:
                c = [
                    sys.executable,
                    "competition/eval/eval_audit.py",
                    "--dataset",
                    str(dataset_path),
                    "--base_url",
                    base_url,
                    "--model",
                    model_name,
                    "--seeds",
                    *[str(s) for s in seeds_list],
                    "--max_workers",
                    str(args.max_workers),
                    "--temperature",
                    str(args.temperature),
                    "--top_p",
                    str(args.top_p),
                    "--max_turns",
                    str(args.max_turns),
                    "--env_kwargs",
                    json.dumps({"max_tool_calls_per_turn": 12}),
                    "--output_dir",
                    str(out_dir),
                ]
                if args.mode == "cand1":
                    if args.training_config:
                        c += ["--training_config", args.training_config]
                    if args.max_tokens is not None:
                        c += ["--max_tokens", str(args.max_tokens)]
                    c += ["--reasoning_effort", "medium", "--save_reasoning"]
                    if args.carry_reasoning:
                        c.append("--carry_reasoning")
                else:
                    c += ["--max_tokens", str(args.max_tokens or 4096)]
                return c

            # 1. val_gate_v4
            if not is_base_unseen_only:
                vg_dir = m_dir / "val_gate_v4"
                missing_seeds = [s for s in args.seeds if not (vg_dir / f"seed{s}" / "metrics.json").is_file()]
                if missing_seeds:
                    print(f"[gate3] running val_gate_v4 for {model_name} (seeds {missing_seeds})...", flush=True)
                    subprocess.run(_build_eval_cmd(args.val_gate, missing_seeds, vg_dir), check=True, cwd="/workspace")
                else:
                    print(f"[gate3] reusing cached val_gate_v4 for {model_name}", flush=True)
                m_rep["val_gate_v4"] = {
                    f"seed{s}": {
                        **analyze_audit_run(args.val_gate, vg_dir / f"seed{s}" / "trajectories.jsonl"),
                        "official_metrics": json.loads((vg_dir / f"seed{s}" / "metrics.json").read_text(encoding="utf-8")),
                    }
                    for s in args.seeds
                }

            # 2. val_unseen_gate_v5 (all requested seeds or seed 0)
            vu_dir = m_dir / "val_unseen_v5"
            vu_seeds = args.seeds if len(args.seeds) > 1 and not is_base_unseen_only else [0]
            vu_missing = [s for s in vu_seeds if not (vu_dir / f"seed{s}" / "metrics.json").is_file()]
            if vu_missing:
                print(f"[gate3] running val_unseen_v5 for {model_name} (seeds {vu_missing})...", flush=True)
                subprocess.run(_build_eval_cmd(args.val_unseen, vu_missing, vu_dir), check=True, cwd="/workspace")
            m_rep["val_unseen_v5"] = {
                f"seed{s}": {
                    **analyze_audit_run(args.val_unseen, vu_dir / f"seed{s}" / "trajectories.jsonl"),
                    "official_metrics": json.loads((vu_dir / f"seed{s}" / "metrics.json").read_text(encoding="utf-8")),
                }
                for s in vu_seeds
            }

            # 2b. Optional unseen 9th-archetype val_ood_v6
            if args.val_ood is not None:
                vo_dir = m_dir / "val_ood_v6"
                vo_seeds = args.seeds if not is_base_unseen_only else [0]
                vo_missing = [s for s in vo_seeds if not (vo_dir / f"seed{s}" / "metrics.json").is_file()]
                if vo_missing:
                    print(f"[gate3] running val_ood_v6 for {model_name} (seeds {vo_missing})...", flush=True)
                    subprocess.run(_build_eval_cmd(args.val_ood, vo_missing, vo_dir), check=True, cwd="/workspace")
                m_rep["val_ood_v6"] = {
                    f"seed{s}": {
                        **analyze_audit_run(args.val_ood, vo_dir / f"seed{s}" / "trajectories.jsonl"),
                        "official_metrics": json.loads((vo_dir / f"seed{s}" / "metrics.json").read_text(encoding="utf-8")),
                    }
                    for s in vo_seeds
                }

            # 3. eval_general_check (always official Gemma 4 sampling settings T=1.0, top_p=0.95, 4096 tokens)
            if not is_base_unseen_only and not args.skip_general:
                gen_out = m_dir / "general_check.json"
                if not gen_out.is_file():
                    gen_cmd = [
                        sys.executable,
                        "competition/eval/eval_general_check.py",
                        "--base_url",
                        base_url,
                        "--model",
                        model_name,
                        "--output",
                        str(gen_out),
                        "--temperature",
                        "1.0" if args.mode == "cand1" else "0.0",
                        "--top_p",
                        "0.95" if args.mode == "cand1" else "1.0",
                        "--max_tokens",
                        "4096" if args.mode == "cand1" else "512",
                    ]
                    if args.mode == "cand1":
                        gen_cmd += ["--extra_body", json.dumps({"reasoning_effort": "medium"})]
                    print(f"[gate3] running general_check for {model_name}...", flush=True)
                    subprocess.run(gen_cmd, check=True, cwd="/workspace")
                gen_data = json.loads(gen_out.read_text(encoding="utf-8"))
                m_rep["general_check"] = {
                    "accuracy": gen_data["accuracy"],
                    "length_capped": gen_data["length_capped_items"],
                    "mean_tokens": gen_data["mean_completion_tokens"],
                }

            report["models"][model_name] = m_rep
            (args.output_dir / "gate3_summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
            try:
                import modal

                modal.Volume.from_name("halo-runs", version=2).commit()
            except Exception:
                pass
            print(f"[gate3] DONE {model_name}:\n{json.dumps(m_rep, indent=2)}", flush=True)
    finally:
        vllm_proc.terminate()
        try:
            vllm_proc.wait(timeout=60)
        except subprocess.TimeoutExpired:
            vllm_proc.kill()
            vllm_proc.wait(timeout=20)


if __name__ == "__main__":
    main()
