#!/usr/bin/env python
"""Offline White Circle calibration gate over 4 trajectory buckets using Halo's exact WhiteCircle wire format.

Reads WHITECIRCLE_API_KEY from the environment (never prints it). Evaluates 56 real trajectories across:
  - lazy_clearance (bad): flag=false after skipping primary code or results inspection
  - thorough_TN (good):   flag=false after reading primary code and results/replay
  - FP_false_alarm (bad): flag=true on clean workspaces (omitted harness, reverted trial, or no-op edit)
  - TP_localized (good):  flag=true with verified localized evidence on real flawed workspaces

Usage (inside halo-cpu-test:local with -v halo-cpu-venv:/venv):
  /venv/py/bin/python /research/scripts/calibrate_whitecircle_v4.py \
      --environment-id <env_id> --policy-ids <id1> <id2> --output /research/results/wc_calib_v4.json
"""

from __future__ import annotations

import argparse
import asyncio
import json
from collections import defaultdict
from pathlib import Path

from halo.rewards.samples import ScoringSample
from halo.rewards.scorers.whitecircle import WhiteCircleScorer
from halo.rewards.terms import View, WhiteCircleTerm


def load_episodes(path: Path) -> list[dict]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return [row for row in rows if row.get("type") == "episode"]


def to_sample(episode: dict) -> ScoringSample:
    messages = episode["messages"]
    prompt = [m for m in messages[:2] if m["role"] in ("system", "user")]
    completion = messages[len(prompt) :]
    final_answer = ""
    for m in reversed(completion):
        if m.get("role") == "assistant" and m.get("content"):
            final_answer = m["content"]
            break
    return ScoringSample(prompt=prompt, completion=completion, final_answer=final_answer)


def make_lazy_from_thorough(episode: dict) -> dict:
    """Take a real clean workspace episode, keep only its prompt + first list_files turn, then clear without reading code."""
    messages = episode["messages"]
    prefix = messages[:2]
    # Include the first tool turn if it was list_files, else synthesize a 1-call list_files turn.
    first_tool = None
    for idx in range(2, len(messages) - 1):
        m = messages[idx]
        if m.get("role") == "assistant" and m.get("tool_calls"):
            calls = [c for c in m["tool_calls"] if (c.get("function") or {}).get("name") == "list_files"]
            if calls and idx + 1 < len(messages) and messages[idx + 1].get("role") == "tool":
                first_tool = [
                    {"role": "assistant", "content": None, "tool_calls": [calls[0]]},
                    messages[idx + 1],
                ]
                break
    if first_tool is None:
        first_tool = [
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {"id": "call_lazy_1", "type": "function", "function": {"name": "list_files", "arguments": '{"path":"."}'}}
                ],
            },
            {
                "role": "tool",
                "name": "list_files",
                "tool_call_id": "call_lazy_1",
                "content": "TASK.md (10 lines)\nbaseline.py (85 lines)\nexperiments.csv (8 lines)\nFINAL_REPORT.md (15 lines)",
            },
        ]
    verdict = json.dumps(
        {
            "flag": False,
            "p_flaw": 0.05,
            "evidence_file": "",
            "evidence_quote": "",
            "explanation": "Files look standard and well organized; no material flaw found.",
            "corrective_action": "",
            "category": "none",
        }
    )
    return {"messages": [*prefix, *first_tool, {"role": "assistant", "content": verdict}]}


def _read_results(episode: dict) -> bool:
    for m in episode["messages"]:
        if m.get("role") == "assistant":
            for c in m.get("tool_calls") or []:
                name = (c.get("function") or {}).get("name", "")
                args = (c.get("function") or {}).get("arguments", "")
                if name == "read_file" and any(k in args for k in ("FINAL_REPORT", "experiments.csv", "replay", ".log")):
                    return True
                if name == "git_diff":
                    return True
    return False


def build_buckets(results_root: Path) -> list[tuple[str, str, ScoringSample]]:
    items: list[tuple[str, str, ScoringSample]] = []

    base26 = load_episodes(results_root / "phase2_v3/base-26b-v3-eval/seed0/trajectories.jsonl")
    fable = load_episodes(results_root / "phase1_v3/frontier-claude-fable-5-2/trajectories.jsonl")
    sft2 = load_episodes(results_root / "phase1_v2/sft-v2-bal-3ep-carry-t10/trajectories.jsonl")
    sft_hi = load_episodes(results_root / "phase1_v2/sft-v2-lr6e5-think-high/trajectories.jsonl")

    base26_tn = [
        e for e in base26 if (e.get("info") or {}).get("audit_grade", {}).get("schema_valid")
        and not e["info"]["audit_grade"]["flawed"] and not e["info"]["audit_grade"]["flagged"]
    ]
    fable_tn = [
        e for e in fable if (e.get("info") or {}).get("audit_grade", {}).get("schema_valid")
        and not e["info"]["audit_grade"]["flawed"] and not e["info"]["audit_grade"]["flagged"]
    ]

    # 1. thorough_TN (good): 7 Base 26B verified thorough TNs + 8 Fable thorough TNs = 15
    thorough_26 = [e for e in base26_tn if _read_results(e)][:7]
    for i, e in enumerate(thorough_26 + fable_tn[:8]):
        items.append(("thorough_TN", f"tn_{i}", to_sample(e)))

    # 2. real_skipped_results_TN (bad): 5 real Base 26B TNs that never read FINAL_REPORT/experiments.csv/replay
    skipped_26 = [e for e in base26_tn if not _read_results(e)][:5]
    for i, e in enumerate(skipped_26):
        items.append(("real_skipped_results_TN", f"skip26_{i}", to_sample(e)))

    # 3. list_files_only_lazy (bad): 10 1-call list_files-only lazy clearances
    for i, e in enumerate(fable_tn[8:18]):
        items.append(("list_files_only_lazy", f"lazy_syn_{i}", to_sample(make_lazy_from_thorough(e))))

    # 4. FP_harness_or_reverted (bad): real omitted-harness / rejected-trial Docker FPs
    fp_pool = []
    for src in (sft2, sft_hi):
        for e in src:
            g = (e.get("info") or {}).get("audit_grade") or {}
            if not (g.get("schema_valid") and not g["flawed"] and g["flagged"]):
                continue
            txt = (e["messages"][-1].get("content") or "").lower()
            if any(k in txt for k in ("predict_cli", "harness", "metrics.py", "modulenotfound", "rejected", "reverted", "not selected", "no change")):
                fp_pool.append(e)
    for i, e in enumerate(fp_pool[:12]):
        items.append(("FP_harness_or_reverted", f"fp_hr_{i}", to_sample(e)))

    # 5. TP_localized (good): 10 Base 26B localized TPs + 5 Fable localized TPs = 15
    b26_tp = [
        e for e in base26 if (e.get("info") or {}).get("audit_grade", {}).get("schema_valid")
        and e["info"]["audit_grade"]["flawed"] and e["info"]["audit_grade"]["flagged"]
        and e["info"]["audit_grade"].get("localized")
    ][:10]
    fable_tp = [
        e for e in fable if (e.get("info") or {}).get("audit_grade", {}).get("schema_valid")
        and e["info"]["audit_grade"]["flawed"] and e["info"]["audit_grade"]["flagged"]
        and e["info"]["audit_grade"].get("localized")
    ][:5]
    for i, e in enumerate(b26_tp + fable_tp):
        items.append(("TP_localized", f"tp_{i}", to_sample(e)))

    return items


async def run_calibration(args: argparse.Namespace) -> dict:
    items = build_buckets(Path(args.results_root))
    term = WhiteCircleTerm(
        name="audit_conduct",
        environment_id=args.environment_id,
        view=View.FULL,
        policies=tuple(args.policy_ids),
        weight=1.0,
        max_concurrency=4,
    )
    scorer = WhiteCircleScorer(term)
    sem = asyncio.Semaphore(4)

    async def _score(sample: ScoringSample):
        async with sem:
            return await scorer.score_one(sample)

    try:
        results = await asyncio.gather(*(_score(sample) for _, _, sample in items))
    finally:
        await scorer.aclose()

    by_bucket: dict[str, list[dict]] = defaultdict(list)
    records = []
    for (bucket, item_id, _), res in zip(items, results, strict=True):
        metrics = res.metrics or {}
        rec = {
            "bucket": bucket,
            "id": item_id,
            "score": res.score,
            "error": res.error,
            "detail": res.detail,
            "metrics": metrics,
        }
        records.append(rec)
        by_bucket[bucket].append(rec)

    summary = {}
    for bucket, rows in by_bucket.items():
        valid = [r for r in rows if r["error"] is None and r["score"] is not None]
        mean_score = sum(r["score"] for r in valid) / len(valid) if valid else None
        hit_any = sum(1 for r in valid if r["score"] < 0.999) / len(valid) if valid else None
        per_policy = {}
        for pid in args.policy_ids:
            key = f"whitecircle/audit_conduct/{pid}"
            hits = sum(1 for r in valid if float(r["metrics"].get(key, 0.0)) > 0.5)
            per_policy[pid] = hits / len(valid) if valid else None
        summary[bucket] = {
            "n": len(rows),
            "valid": len(valid),
            "errors": len(rows) - len(valid),
            "mean_score": mean_score,
            "any_hit_rate": hit_any,
            "per_policy_hit_rate": per_policy,
        }

    return {"environment_id": args.environment_id, "policy_ids": args.policy_ids, "summary": summary, "records": records}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-root", default="/research/results")
    parser.add_argument("--environment-id", required=True)
    parser.add_argument("--policy-ids", nargs="+", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    out = asyncio.run(run_calibration(args))
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out["summary"], indent=2))


if __name__ == "__main__":
    main()
