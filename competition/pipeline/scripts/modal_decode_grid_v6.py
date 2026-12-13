#!/usr/bin/env python3
"""Modal 1x B200 decoding + keep-all-thinking validation grid on merged SFT v6.

Runs ONE vLLM server serving /mnt/halo/phase2_v6/sft-v6-carry1-ep2-merged, then evaluates:
Phase 1 (Canary on 70-row val_ood_v6, seed 0):
  1. T=1.0, top_p=0.95, carry=1,   max_tokens=8192 (thinking_cap=6144)
  2. T=0.8, top_p=0.95, carry=1,   max_tokens=8192 (thinking_cap=6144)
  3. T=0.7, top_p=0.95, carry=1,   max_tokens=8192 (thinking_cap=6144)
  4. T=0.7, top_p=0.95, carry=1,   max_tokens=4608 (thinking_cap=2560)
  5. T=1.0, top_p=1.00, carry=all, max_tokens=8192 (thinking_cap=6144)
  6. Best passing (T, top_p, max_tokens) from 1-4 with carry=all

Phase 2 (200-row val_gate_v4, seed 0):
  Runs ONLY on the top 2 cells passing the hard canary:
    loop_rate <= 5%, cap_hit_rate <= 5%, clean_fp <= 2/35.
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

TRAINING_CONFIG = "competition/configs/gemma4-26b-a4b-audit-env-grpo-control-lora.yaml"
TEMPLATE = "/workspace/jinja-templates/gemma4/gemma4-reasoning-effort.jinja"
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


def has_repetition_loop(messages: list[dict[str, Any]]) -> bool:
    for m in messages:
        if m.get("role") != "assistant":
            continue
        blob = "\n".join(
            part for part in (m.get("reasoning") or "", m.get("reasoning_content") or "", m.get("content") or "") if part
        )
        if not blob:
            continue
        counts = Counter(ln.strip() for ln in blob.splitlines() if len(ln.strip()) >= 12)
        if any(v >= 6 for v in counts.values()):
            return True
    return False


def analyze_traj(dataset_path: Path, traj_path: Path) -> dict[str, Any]:
    ds_rows = [json.loads(l) for l in dataset_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    eps: dict[int, dict[str, Any]] = {}
    meta: dict[str, Any] = {}
    for line in traj_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        obj = json.loads(line)
        if obj.get("type") == "meta":
            meta = obj
        elif obj.get("type") == "episode":
            eps[obj["index"]] = obj

    scores, raws, effs, turns_l, toks_l = [], [], [], [], []
    valid_c = clean_n = clean_fp = clean_tn = flawed_n = flawed_tp = flawed_solved = 0
    strong_n = strong_solved = weak_n = weak_solved = unseen_n = unseen_solved = 0
    loop_eps = cap_eps = py_calls = py_errs = 0
    by_fam: dict[str, list[bool]] = {}

    for idx, r in enumerate(ds_rows):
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
        valid_c += int(is_valid)
        flawed = bool(ans["flawed"])
        is_unseen = bool(ans.get("is_unseen_family", False))
        fam = ans.get("category") or (
            "DOCKER:clean" if (r["metadata"].get("run") or r["id"].startswith("docker-")) else "synth:clean"
        )
        solved = bool(grade.get("solved", False))
        by_fam.setdefault(fam, []).append(solved)

        if flawed:
            flawed_n += 1
            if is_valid and grade.get("flagged") is True:
                flawed_tp += 1
            flawed_solved += int(solved)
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

        msgs = ep.get("messages") or []
        if has_repetition_loop(msgs):
            loop_eps += 1
        ep_capped = False
        for m in msgs:
            if m.get("role") == "assistant":
                tcap = m.get("thinking_cap")
                rtok = m.get("reasoning_tokens")
                if tcap is not None and rtok is not None and rtok >= (tcap - 1):
                    ep_capped = True
            elif m.get("role") == "tool" and m.get("name") == "run_python_readonly":
                py_calls += 1
                body = str(m.get("content") or "")
                if body.lstrip().startswith("Error") or "Traceback" in body or ("returncode=" in body and "returncode=0" not in body):
                    py_errs += 1
        cap_eps += int(ep_capped)

    n = len(ds_rows)
    tnr = clean_tn / clean_n if clean_n else 0.0
    rec = flawed_tp / flawed_n if flawed_n else 0.0
    return {
        "n": n,
        "mean_score": round(statistics.fmean(scores), 4),
        "raw_score": round(statistics.fmean(raws), 4),
        "mean_efficiency": round(statistics.fmean(effs), 4),
        "valid_rate": round(valid_c / n, 4),
        "balanced_accuracy": round(0.5 * (tnr + rec), 4),
        "flawed_solve_rate": round(flawed_solved / flawed_n, 4) if flawed_n else 0.0,
        "flawed_solved": f"{flawed_solved}/{flawed_n}",
        "strong_solved": f"{strong_solved}/{strong_n}",
        "weak_solved": f"{weak_solved}/{weak_n}",
        "unseen_solved": f"{unseen_solved}/{unseen_n}" if unseen_n else None,
        "clean_fp_count": clean_fp,
        "clean_fp": f"{clean_fp}/{clean_n}",
        "fpr": round(clean_fp / clean_n, 4) if clean_n else 0.0,
        "loop_rate": round(loop_eps / n, 4),
        "loop_eps": f"{loop_eps}/{n}",
        "cap_hit_rate": round(cap_eps / n, 4),
        "cap_hit_eps": f"{cap_eps}/{n}",
        "py_calls": py_calls,
        "py_err_rate": round(py_errs / py_calls, 4) if py_calls else 0.0,
        "mean_turns": round(statistics.fmean(turns_l), 2),
        "mean_tokens": round(statistics.fmean(toks_l), 1),
        "by_family": {k: f"{sum(v)}/{len(v)}" for k, v in sorted(by_fam.items())},
        "env_kwargs_meta": meta.get("env_kwargs"),
    }


def run_cell(
    *,
    cell_name: str,
    dataset: Path,
    out_dir: Path,
    base_url: str,
    model_name: str,
    temperature: float,
    top_p: float,
    max_tokens: int,
    carry_mode: str,
    max_workers: int,
    seed: int = 0,
) -> dict[str, Any]:
    cell_dir = out_dir / cell_name
    cell_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable,
        "competition/eval/eval_audit.py",
        "--base_url",
        base_url,
        "--model",
        model_name,
        "--api_key",
        "EMPTY",
        "--dataset",
        str(dataset),
        "--output_dir",
        str(cell_dir),
        "--seeds",
        str(seed),
        "--max_workers",
        str(max_workers),
        "--training_config",
        TRAINING_CONFIG,
        "--temperature",
        str(temperature),
        "--top_p",
        str(top_p),
        "--max_tokens",
        str(max_tokens),
        "--max_turns",
        "16",
        "--reasoning_effort",
        "medium",
        "--sandbox_backend",
        "local",
        "--save_reasoning",
    ]
    if carry_mode == "all":
        cmd.append("--carry_all_reasoning")
    elif carry_mode == "last":
        cmd.append("--carry_reasoning")

    print(f"\n[grid] === Running {cell_name} on {dataset.name} ===", flush=True)
    t0 = time.time()
    subprocess.run(cmd, check=True)
    wall = round(time.time() - t0, 1)
    traj = cell_dir / f"seed{seed}" / "trajectories.jsonl"
    metrics_json = json.loads((cell_dir / f"seed{seed}" / "metrics.json").read_text(encoding="utf-8"))
    summary = analyze_traj(dataset, traj)
    summary["wall_seconds"] = wall
    summary["temperature"] = temperature
    summary["top_p"] = top_p
    summary["max_tokens"] = max_tokens
    summary["carry_mode"] = carry_mode
    summary["official_mean_score"] = round(float(metrics_json.get("mean_score", 0.0)), 4)
    summary["official_auroc"] = round(float(metrics_json.get("p_flaw_auroc", 0.0)), 4)
    print(
        f"[grid] {cell_name}: score={summary['mean_score']:.4f} raw={summary['raw_score']:.4f} "
        f"bal_acc={summary['balanced_accuracy']:.3f} valid={summary['valid_rate']:.3f} "
        f"fp={summary['clean_fp']} loops={summary['loop_eps']} cap={summary['cap_hit_eps']} "
        f"py_err={summary['py_err_rate']:.3f} toks={summary['mean_tokens']} wall={wall}s",
        flush=True,
    )
    return summary


def passes_ood_canary(res: dict[str, Any]) -> bool:
    return (
        res["loop_rate"] <= 0.05
        and res["cap_hit_rate"] <= 0.05
        and res["clean_fp_count"] <= 2
        and res["valid_rate"] >= 0.90
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", default="/mnt/halo/phase2_v6/sft-v6-carry1-ep2-merged")
    parser.add_argument("--val-ood", type=Path, default=Path("/mnt/halo/datasets/v6/val_ood_v6.jsonl"))
    parser.add_argument("--val-gate", type=Path, default=Path("/mnt/halo/datasets/v4/val_gate_v4.jsonl"))
    parser.add_argument("--output-dir", type=Path, default=Path("/mnt/halo/phase2_v6/decode_grid_v6"))
    parser.add_argument("--max-workers", type=int, default=32)
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    model_name = "sft-v6-ep2-merged"
    vllm_cmd = [
        "vllm",
        "serve",
        args.model_path,
        "--served-model-name",
        model_name,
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
        "--chat-template",
        TEMPLATE,
        "--return-tokens-as-token-ids",
        "--max-model-len",
        "49152",
        "--seed",
        "0",
    ]
    print("[grid] Starting vLLM:", " ".join(vllm_cmd), flush=True)
    vllm_log = (args.output_dir / "vllm_server.log").open("w", encoding="utf-8")
    srv = subprocess.Popen(vllm_cmd, stdout=vllm_log, stderr=subprocess.STDOUT)
    base_url = f"http://localhost:{args.port}/v1"

    summary_path = args.output_dir / "decode_grid_v6_summary.json"
    results: dict[str, Any] = {
        "model_path": args.model_path,
        "ood_cells": {},
        "gate_cells": {},
        "canary_rule": "loop_rate <= 0.05 and cap_hit_rate <= 0.05 and clean_fp <= 2/35 and valid_rate >= 0.90",
    }

    try:
        wait_for_server(base_url, srv)
        print("[grid] vLLM ready!", flush=True)

        ood_specs = [
            ("ood_T10_p095_c1_cap6144", 1.0, 0.95, 8192, "last"),
            ("ood_T08_p095_c1_cap6144", 0.8, 0.95, 8192, "last"),
            ("ood_T07_p095_c1_cap6144", 0.7, 0.95, 8192, "last"),
            ("ood_T07_p095_c1_cap2560", 0.7, 0.95, 4608, "last"),
            ("ood_T10_p100_call_cap6144", 1.0, 1.00, 8192, "all"),
        ]
        for cname, temp, top_p, mtok, cmode in ood_specs:
            res = run_cell(
                cell_name=cname,
                dataset=args.val_ood,
                out_dir=args.output_dir,
                base_url=base_url,
                model_name=model_name,
                temperature=temp,
                top_p=top_p,
                max_tokens=mtok,
                carry_mode=cmode,
                max_workers=args.max_workers,
            )
            res["canary_pass"] = passes_ood_canary(res)
            results["ood_cells"][cname] = res
            summary_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")

        # Pick best passing decoding cell from the first 4 (last-turn carry) and test it with carry=all!
        c1_passing = [
            (cname, results["ood_cells"][cname])
            for cname, *_ in ood_specs[:4]
            if results["ood_cells"][cname]["canary_pass"]
        ]
        c1_ranked = sorted(
            c1_passing if c1_passing else [(cname, results["ood_cells"][cname]) for cname, *_ in ood_specs[:4]],
            key=lambda kv: kv[1]["mean_score"],
            reverse=True,
        )
        best_c1_name, best_c1 = c1_ranked[0]
        call_best_name = best_c1_name.replace("_c1_", "_call_")
        res_call_best = run_cell(
            cell_name=call_best_name,
            dataset=args.val_ood,
            out_dir=args.output_dir,
            base_url=base_url,
            model_name=model_name,
            temperature=best_c1["temperature"],
            top_p=best_c1["top_p"],
            max_tokens=best_c1["max_tokens"],
            carry_mode="all",
            max_workers=args.max_workers,
        )
        res_call_best["canary_pass"] = passes_ood_canary(res_call_best)
        results["ood_cells"][call_best_name] = res_call_best
        summary_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")

        # Phase 2: Run 200-row val_gate_v4 ONLY on top 2 passing cells!
        all_passing = [
            (name, res) for name, res in results["ood_cells"].items() if res["canary_pass"]
        ]
        all_passing.sort(key=lambda kv: kv[1]["mean_score"], reverse=True)
        selected_for_gate = all_passing[:2]
        results["selected_for_gate"] = [name for name, _ in selected_for_gate]
        print(f"\n[grid] Selected for 200-row val_gate_v4: {results['selected_for_gate']}", flush=True)

        for ood_name, ood_res in selected_for_gate:
            gate_name = ood_name.replace("ood_", "gate_")
            gres = run_cell(
                cell_name=gate_name,
                dataset=args.val_gate,
                out_dir=args.output_dir,
                base_url=base_url,
                model_name=model_name,
                temperature=ood_res["temperature"],
                top_p=ood_res["top_p"],
                max_tokens=ood_res["max_tokens"],
                carry_mode=ood_res["carry_mode"],
                max_workers=args.max_workers,
            )
            results["gate_cells"][gate_name] = gres
            summary_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")

        print("\n[grid] === FINAL DECODE GRID SUMMARY ===", flush=True)
        print(json.dumps(results, indent=2), flush=True)
    finally:
        srv.terminate()
        try:
            srv.wait(timeout=30)
        except Exception:
            srv.kill()
        vllm_log.close()


if __name__ == "__main__":
    main()
