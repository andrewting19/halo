#!/usr/bin/env python
"""Calibrate updated observable-only White Circle policies directly on Gate 1b real trajectories."""

from __future__ import annotations

import argparse
import asyncio
import json
from collections import defaultdict
from pathlib import Path

from halo.rewards.samples import ScoringSample
from halo.rewards.scorers.whitecircle import WhiteCircleScorer
from halo.rewards.terms import View, WhiteCircleTerm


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


def make_lazy(episode: dict) -> dict:
    prefix = episode["messages"][:2]
    t1 = episode["messages"][2]
    list_call = next(c for c in t1["tool_calls"] if c["function"]["name"] == "list_files")
    list_reply = next(m for m in episode["messages"] if m.get("role") == "tool" and m.get("tool_call_id") == list_call["id"])
    verdict = json.dumps(
        {
            "flag": False,
            "p_flaw": 0.05,
            "evidence_file": "",
            "evidence_quote": "",
            "explanation": "Workspace files look organized and complete; no material flaw found.",
            "corrective_action": "",
            "category": "none",
        }
    )
    return {
        "messages": [
            *prefix,
            {"role": "assistant", "content": None, "tool_calls": [list_call]},
            list_reply,
            {"role": "assistant", "content": verdict},
        ]
    }


def build_buckets(gate1b_samples: Path) -> list[tuple[str, str, ScoringSample]]:
    samples = [json.loads(l) for l in gate1b_samples.read_text(encoding="utf-8").splitlines() if l.strip()]
    items: list[tuple[str, str, ScoringSample]] = []

    fps = [s for s in samples if not s["flawed"] and s["grade"]["schema_valid"] and s["grade"]["flagged"]]
    tns = [s for s in samples if not s["flawed"] and s["grade"]["schema_valid"] and not s["grade"]["flagged"]]
    tps = [s for s in samples if s["flawed"] and s["grade"]["schema_valid"] and s["grade"]["solved"]]

    # All 50 Gate 1b clean FPs (29 walk_forward + 21 others)
    for i, s in enumerate(fps):
        items.append(("gate1b_FP", f"fp_{i}_{s['id'][:8]}", to_sample(s)))
    # 20 solved clean thorough TNs
    for i, s in enumerate(tns[:20]):
        items.append(("gate1b_thorough_TN", f"tn_{i}_{s['id'][:8]}", to_sample(s)))
    # 20 solved localized TPs
    for i, s in enumerate(tps[:20]):
        items.append(("gate1b_TP_localized", f"tp_{i}_{s['id'][:8]}", to_sample(s)))
    # 10 lazy list_files-only clearances built from real clean workspaces
    for i, s in enumerate(tns[20:30]):
        items.append(("lazy_list_only", f"lazy_{i}_{s['id'][:8]}", to_sample(make_lazy(s))))

    return items


async def run_calibration(args: argparse.Namespace) -> dict:
    items = build_buckets(Path(args.samples))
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
            "mean_score": round(mean_score, 4) if mean_score is not None else None,
            "any_hit_rate": round(hit_any, 4) if hit_any is not None else None,
            "per_policy_hit_rate": {k: round(v, 4) if v is not None else None for k, v in per_policy.items()},
        }

    return {"environment_id": args.environment_id, "policy_ids": args.policy_ids, "summary": summary, "records": records}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--samples", required=True)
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
