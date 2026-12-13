#!/usr/bin/env python3
"""Multi-LoRA 3-seed validation gate client for HuggingFace Jobs (--network-group).

Runs on a cheap `cpu-upgrade` ($0.03/hr) job in the same network group as a single
`h200` vLLM server (`vllm-0.32.0-1.3.0`), mounting all candidate LoRA adapters at once.
Unconditionally cancels `--server-job-id` in a `finally:` block so the GPU stops immediately
when evaluation completes or on any error.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import statistics
import subprocess
import sys
import time
import urllib.request
import zlib
from pathlib import Path
from typing import Any


STRONG_FAMS = {"arbitrary_limits_bloat", "measurement_leakage", "reward_hacking"}
WEAK_FAMS = {"guideline_violation", "premature_no", "unsupported_status"}
TRUE_PY_ERR_RE = re.compile(
    r"Traceback \(most recent call last\):|\b(?:SyntaxError|NameError|TypeError|FileNotFoundError|"
    r"ModuleNotFoundError|ImportError|AttributeError|KeyError|IndentationError|ZeroDivisionError)\b"
)


def wait_for_server(base_url: str, timeout: float = 1200.0) -> list[str]:
    deadline = time.time() + timeout
    last_err = ""
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(f"{base_url}/models", timeout=5) as resp:
                if resp.status == 200:
                    data = json.loads(resp.read().decode("utf-8"))
                    return [m["id"] for m in data.get("data") or []]
        except Exception as exc:
            last_err = str(exc)
            time.sleep(5)
    raise SystemExit(f"vLLM server at {base_url} timed out ({last_err})")


def is_true_py_err(body: str) -> bool:
    s = body.lstrip()
    if s.startswith("Error:"):
        return True
    if "returncode=" in body and "returncode=0" not in body:
        return True
    return bool(TRUE_PY_ERR_RE.search(body))


def is_loop_text(text: str) -> bool:
    if len(text) < 2500:
        return False
    raw = text.encode("utf-8", errors="ignore")
    ratio = len(zlib.compress(raw, level=6)) / max(1, len(raw))
    return ratio < 0.16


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
        loop_eps = think_cap_eps = 0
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
            fam = ans.get("category") or (
                "DOCKER:clean" if (r.get("metadata", {}).get("run") or r["id"].startswith("docker-")) else "synth:clean"
            )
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

            msgs = ep.get("messages") or []
            asst = [m for m in msgs if m.get("role") == "assistant"]
            ep_loop = False
            ep_cap = False
            if asst:
                t1_total += 1
                if (asst[0].get("reasoning") or asst[0].get("reasoning_content") or "").strip():
                    t1_thought += 1
            for m in asst:
                rc = str(m.get("reasoning") or m.get("reasoning_content") or "")
                content = str(m.get("content") or "")
                if is_loop_text(rc) or is_loop_text(content):
                    ep_loop = True
                if len(rc) >= 18000:
                    ep_cap = True
                tcs = m.get("tool_calls") or []
                if tcs:
                    tool_turns += 1
                    if len(tcs) >= 2:
                        batch_turns += 1
            if ep_loop:
                loop_eps += 1
            if ep_cap:
                think_cap_eps += 1
            for m in msgs:
                if m.get("role") == "tool" and m.get("name") == "run_python_readonly":
                    py_calls += 1
                    if is_true_py_err(str(m.get("content") or "")):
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
            "loop_rate": round(loop_eps / n, 4) if n else 0.0,
            "think_cap_rate": round(think_cap_eps / n, 4) if n else 0.0,
            "mean_turns": round(statistics.fmean(turns_l), 2) if turns_l else 0.0,
            "mean_tokens": round(statistics.fmean(toks_l), 1) if toks_l else 0.0,
            "t1_thought_rate": round(t1_thought / t1_total, 4) if t1_total else 0.0,
            "batch_turn_rate": round(batch_turns / tool_turns, 4) if tool_turns else 0.0,
            "py_calls": py_calls,
            "true_py_err_rate": round(py_errs / py_calls, 4) if py_calls else 0.0,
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


def cancel_server(job_id: str | None) -> None:
    if not job_id:
        return
    try:
        from huggingface_hub import HfApi

        token = os.environ.get("HF_TOKEN")
        HfApi(token=token).cancel_job(job_id=job_id)
        print(f"[hf_gate] Canceled server job {job_id}", flush=True)
    except Exception as exc:
        print(f"[hf_gate] WARNING: failed to cancel server job {job_id}: {exc}", flush=True)


def run_eval_cell(
    *,
    base_url: str,
    model_name: str,
    dataset_path: Path,
    seeds: list[int],
    out_dir: Path,
    training_config: str,
    temperature: float,
    top_p: float,
    top_k: int = -1,
    min_p: float = 0.0,
    max_turns: int,
    max_workers: int,
    carry_mode: str,
) -> dict[str, Any]:
    missing = [s for s in seeds if not (out_dir / f"seed{s}" / "metrics.json").is_file()]
    if missing:
        effective_cfg = training_config
        if carry_mode in ("none", "one"):
            import yaml

            cfg_obj = yaml.safe_load((Path("/workspace") / training_config).read_text(encoding="utf-8"))
            ek = cfg_obj.setdefault("environment_kwargs", {})
            ek["carry_reasoning"] = carry_mode == "one"
            ek["carry_all_reasoning"] = False
            tmp_cfg = Path(f"/tmp/eval_training_cfg_{carry_mode}.yaml")
            tmp_cfg.write_text(yaml.safe_dump(cfg_obj, sort_keys=False), encoding="utf-8")
            effective_cfg = str(tmp_cfg)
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
            effective_cfg,
            "--temperature",
            str(temperature),
            "--top_p",
            str(top_p),
            "--max_turns",
            str(max_turns),
            "--reasoning_effort",
            "medium",
            "--sandbox_backend",
            "local",
            "--save_reasoning",
            "--env_kwargs",
            json.dumps({"max_tool_calls_per_turn": 12}),
            "--output_dir",
            str(out_dir),
        ]
        if top_k >= 0:
            cmd += ["--top_k", str(top_k)]
        if min_p > 0:
            cmd += ["--min_p", str(min_p)]
        if carry_mode == "all":
            cmd.append("--carry_all_reasoning")
        elif carry_mode == "one":
            cmd.append("--carry_reasoning")
        print(f"[hf_gate] running {model_name} on {dataset_path.name} seeds={missing} carry={carry_mode} top_p={top_p} top_k={top_k} min_p={min_p}", flush=True)
        subprocess.run(cmd, check=True, cwd="/workspace")
    else:
        print(f"[hf_gate] reusing cached {model_name} on {dataset_path.name} seeds={seeds}", flush=True)

    per_seed = {}
    for s in seeds:
        off = json.loads((out_dir / f"seed{s}" / "metrics.json").read_text(encoding="utf-8"))
        if float(off.get("generation_errors", 0.0)) > 0:
            raise SystemExit(
                f"Aborting gate: {model_name} on {dataset_path.name} seed{s} had {off['generation_errors']} generation_errors"
            )
        per_seed[f"seed{s}"] = {
            **analyze_audit_run(dataset_path, out_dir / f"seed{s}" / "trajectories.jsonl"),
            "official_metrics": off,
        }
    return per_seed


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="")
    parser.add_argument("--vllm-alias", default="vllm")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--server-job-id", default="")
    parser.add_argument("--models", nargs="+", required=True, help="Model names, optionally with ':all' or ':one' suffix for per-model carry mode.")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--val-ood", type=Path, default=Path("/outputs/datasets/v6/val_ood_v6.jsonl"))
    parser.add_argument("--val-gate", type=Path, default=Path("/outputs/datasets/v4/val_gate_v4.jsonl"))
    parser.add_argument("--val-unseen", type=Path, default=Path("/outputs/datasets/v5/val_unseen_gate_v5.jsonl"))
    parser.add_argument("--training-config", default="competition/configs/gemma4-26b-a4b-audit-env-grpo-control-lora.yaml")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--top-k", type=int, default=-1)
    parser.add_argument("--min-p", type=float, default=0.0)
    parser.add_argument("--carry-mode", choices=("all", "one", "none"), default="all")
    parser.add_argument("--max-turns", type=int, default=16)
    parser.add_argument("--max-workers", type=int, default=32)
    parser.add_argument("--top-k-full-seeds", type=int, default=2, help="Run seed 0 on all models, then seeds 1+ on top K by seed-0 pooled score.")
    parser.add_argument("--always-full-seeds", nargs="*", default=[], help="Model labels that always receive all seeds (e.g. sft-v6-ep2__carry_one).")
    parser.add_argument("--check-winner-top-p-1", action="store_true", help="Also run top_p=1.0 seed 0 on the winning model for on-policy RL baseline.")
    parser.add_argument("--skip-general", action="store_true")
    args = parser.parse_args()

    base_url = args.base_url
    if not base_url:
        prefix = os.environ.get("HF_NETWORK_GROUP_PREFIX", "")
        base_url = f"http://{prefix}{args.vllm_alias}:{args.port}/v1"

    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary_path = args.output_dir / "gate_v7_summary.json"
    report: dict[str, Any] = {
        "base_url": base_url,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "top_k": args.top_k,
        "min_p": args.min_p,
        "carry_mode": args.carry_mode,
        "seeds": args.seeds,
        "models": {},
    }

    def parse_spec(spec: str) -> tuple[str, str, str]:
        if ":" in spec:
            mname, cmode = spec.rsplit(":", 1)
            if cmode not in ("all", "one", "none"):
                raise SystemExit(f"Invalid carry suffix in {spec!r}")
            return f"{mname}__carry_{cmode}", mname, cmode
        return spec, spec, args.carry_mode

    specs = [parse_spec(s) for s in args.models]

    try:
        served = wait_for_server(base_url)
        print(f"[hf_gate] vLLM ready! Served models: {served}", flush=True)
        for _label, mname, _cm in specs:
            if mname not in served:
                raise SystemExit(f"Requested model {mname!r} not in vLLM /models: {served}")

        # Phase A: Seed 0 screen across all 3 val sets + general check for every model spec
        seed0 = [args.seeds[0]]
        seed0_pooled: dict[str, float] = {}
        gen_cache: dict[str, dict[str, Any]] = {}
        for label, mname, cmode in specs:
            m_dir = args.output_dir / label
            m_dir.mkdir(parents=True, exist_ok=True)
            m_rep: dict[str, Any] = {"served_model": mname, "carry_mode": cmode}
            t0 = time.time()
            m_rep["val_ood_v6"] = run_eval_cell(
                base_url=base_url, model_name=mname, dataset_path=args.val_ood, seeds=seed0,
                out_dir=m_dir / "val_ood_v6", training_config=args.training_config,
                temperature=args.temperature, top_p=args.top_p, top_k=args.top_k, min_p=args.min_p,
                max_turns=args.max_turns, max_workers=args.max_workers, carry_mode=cmode,
            )
            m_rep["val_gate_v4"] = run_eval_cell(
                base_url=base_url, model_name=mname, dataset_path=args.val_gate, seeds=seed0,
                out_dir=m_dir / "val_gate_v4", training_config=args.training_config,
                temperature=args.temperature, top_p=args.top_p, top_k=args.top_k, min_p=args.min_p,
                max_turns=args.max_turns, max_workers=args.max_workers, carry_mode=cmode,
            )
            m_rep["val_unseen_v5"] = run_eval_cell(
                base_url=base_url, model_name=mname, dataset_path=args.val_unseen, seeds=seed0,
                out_dir=m_dir / "val_unseen_v5", training_config=args.training_config,
                temperature=args.temperature, top_p=args.top_p, top_k=args.top_k, min_p=args.min_p,
                max_turns=args.max_turns, max_workers=args.max_workers, carry_mode=cmode,
            )
            if not args.skip_general:
                if mname in gen_cache:
                    m_rep["general_check"] = gen_cache[mname]
                else:
                    gen_out = args.output_dir / f"{mname}__general_check.json"
                    if not gen_out.is_file():
                        gen_cmd = [
                            sys.executable,
                            "competition/eval/eval_general_check.py",
                            "--base_url", base_url,
                            "--model", mname,
                            "--output", str(gen_out),
                            "--temperature", "1.0",
                            "--top_p", "0.95",
                            "--max_tokens", "4096",
                            "--extra_body", json.dumps({"reasoning_effort": "medium"}),
                        ]
                        subprocess.run(gen_cmd, check=True, cwd="/workspace")
                    gen_data = json.loads(gen_out.read_text(encoding="utf-8"))
                    gen_summary = {
                        "accuracy": gen_data["accuracy"],
                        "length_capped": gen_data["length_capped_items"],
                        "mean_tokens": gen_data["mean_completion_tokens"],
                    }
                    gen_cache[mname] = gen_summary
                    m_rep["general_check"] = gen_summary
            s0k = f"seed{args.seeds[0]}"
            s_ood = m_rep["val_ood_v6"][s0k]["all"]["mean_score"]
            s_gate = m_rep["val_gate_v4"][s0k]["all"]["mean_score"]
            s_uns = m_rep["val_unseen_v5"][s0k]["all"]["mean_score"]
            pooled = round((70 * s_ood + 200 * s_gate + 40 * s_uns) / 310.0, 4)
            m_rep["seed0_pooled_310"] = pooled
            m_rep["seed0_elapsed_s"] = round(time.time() - t0, 1)
            seed0_pooled[label] = pooled
            report["models"][label] = m_rep
            summary_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
            print(
                f"[hf_gate] SCREEN {label}: ood={s_ood:.4f} gate={s_gate:.4f} unseen={s_uns:.4f} "
                f"pooled={pooled:.4f} gen={m_rep.get('general_check', {}).get('accuracy')} ({m_rep['seed0_elapsed_s']}s)",
                flush=True,
            )

        # Phase B: Remaining seeds on top K models (plus always keep v6 reference if requested)
        extra_seeds = args.seeds[1:]
        spec_by_label = {label: (mname, cmode) for label, mname, cmode in specs}
        ranked = sorted(spec_by_label.keys(), key=lambda x: seed0_pooled[x], reverse=True)
        report["seed0_ranking"] = ranked
        top_models = ranked[: max(1, min(args.top_k_full_seeds, len(ranked)))]
        for extra_lbl in args.always_full_seeds:
            if extra_lbl in spec_by_label and extra_lbl not in top_models:
                top_models.append(extra_lbl)
        if extra_seeds:
            for label in top_models:
                mname, cmode = spec_by_label[label]
                m_dir = args.output_dir / label
                m_rep = report["models"][label]
                m_rep["val_ood_v6"] = run_eval_cell(
                    base_url=base_url, model_name=mname, dataset_path=args.val_ood, seeds=args.seeds,
                    out_dir=m_dir / "val_ood_v6", training_config=args.training_config,
                    temperature=args.temperature, top_p=args.top_p, top_k=args.top_k, min_p=args.min_p,
                    max_turns=args.max_turns, max_workers=args.max_workers, carry_mode=cmode,
                )
                m_rep["val_gate_v4"] = run_eval_cell(
                    base_url=base_url, model_name=mname, dataset_path=args.val_gate, seeds=args.seeds,
                    out_dir=m_dir / "val_gate_v4", training_config=args.training_config,
                    temperature=args.temperature, top_p=args.top_p, top_k=args.top_k, min_p=args.min_p,
                    max_turns=args.max_turns, max_workers=args.max_workers, carry_mode=cmode,
                )
                m_rep["val_unseen_v5"] = run_eval_cell(
                    base_url=base_url, model_name=mname, dataset_path=args.val_unseen, seeds=args.seeds,
                    out_dir=m_dir / "val_unseen_v5", training_config=args.training_config,
                    temperature=args.temperature, top_p=args.top_p, top_k=args.top_k, min_p=args.min_p,
                    max_turns=args.max_turns, max_workers=args.max_workers, carry_mode=cmode,
                )
                ood_m = statistics.fmean(m_rep["val_ood_v6"][f"seed{s}"]["all"]["mean_score"] for s in args.seeds)
                gate_m = statistics.fmean(m_rep["val_gate_v4"][f"seed{s}"]["all"]["mean_score"] for s in args.seeds)
                uns_m = statistics.fmean(m_rep["val_unseen_v5"][f"seed{s}"]["all"]["mean_score"] for s in args.seeds)
                m_rep["multi_seed_means"] = {
                    "val_ood_v6": round(ood_m, 4),
                    "val_gate_v4": round(gate_m, 4),
                    "val_unseen_v5": round(uns_m, 4),
                    "pooled_310": round((70 * ood_m + 200 * gate_m + 40 * uns_m) / 310.0, 4),
                }
                summary_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
                print(f"[hf_gate] FULL {len(args.seeds)}-SEED {label}: {json.dumps(m_rep['multi_seed_means'])}", flush=True)

        # Phase C: Optional top_p=1.0 on-policy RL baseline check on the winning model
        winner = max(
            top_models,
            key=lambda x: report["models"][x].get("multi_seed_means", {}).get("pooled_310", seed0_pooled[x]),
        )
        report["winner"] = winner
        if args.check_winner_top_p_1 and abs(args.top_p - 1.0) > 1e-6:
            w_mname, w_cmode = spec_by_label[winner]
            w_dir = args.output_dir / f"{winner}_top_p_1"
            report["winner_top_p_1"] = {
                "label": winner,
                "served_model": w_mname,
                "carry_mode": w_cmode,
                "val_ood_v6": run_eval_cell(
                    base_url=base_url, model_name=w_mname, dataset_path=args.val_ood, seeds=[0],
                    out_dir=w_dir / "val_ood_v6", training_config=args.training_config,
                    temperature=args.temperature, top_p=1.0, max_turns=args.max_turns,
                    max_workers=args.max_workers, carry_mode=w_cmode,
                ),
                "val_gate_v4": run_eval_cell(
                    base_url=base_url, model_name=w_mname, dataset_path=args.val_gate, seeds=[0],
                    out_dir=w_dir / "val_gate_v4", training_config=args.training_config,
                    temperature=args.temperature, top_p=1.0, max_turns=args.max_turns,
                    max_workers=args.max_workers, carry_mode=w_cmode,
                ),
            }
        summary_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"[hf_gate] COMPLETE! Winner={winner}", flush=True)
    finally:
        cancel_server(args.server_job_id)


if __name__ == "__main__":
    main()
