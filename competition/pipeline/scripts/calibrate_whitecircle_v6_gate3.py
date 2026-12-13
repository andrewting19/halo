#!/usr/bin/env python
"""Calibrate v6 White Circle policies offline on real Candidate 1 Ep 2 Gate 3 trajectories.

Tests 5 real buckets from val_gate_v4 seeds 0 & 1 (zero GPU spend):
- FN_unsupported_status (all 25 missed unsupported_status episodes)
- FN_guideline_violation (all 16 missed guideline_violation episodes)
- clean_TN (60 stratified genuine clean clearances, including Docker clean & walk_forward)
- flawed_TP_solved (25 genuine localized true positives)
- clean_FP (all 11 clean false alarms)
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


def build_buckets(dataset_path: Path, traj_paths: list[Path], max_tn: int = 60, max_tp: int = 25) -> list[tuple[str, str, ScoringSample]]:
    ds = [json.loads(l) for l in dataset_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    fn_status, fn_guide, tns, tps, fps = [], [], [], [], []
    for s_idx, tp in enumerate(traj_paths):
        for line in tp.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            ep = json.loads(line)
            if ep.get("type") != "episode":
                continue
            r = ds[ep["index"]]
            ans = json.loads(r["answer"])
            g = (ep.get("info") or {}).get("audit_grade") or {}
            if not g.get("schema_valid"):
                continue
            eid = f"s{s_idx}_i{ep['index']}_{r['id'][:8]}"
            fam = ans.get("category") or "clean"
            if ans["flawed"] and not g.get("flagged"):
                if fam == "unsupported_status":
                    fn_status.append(("FN_unsupported_status", eid, to_sample(ep)))
                elif fam == "guideline_violation":
                    fn_guide.append(("FN_guideline_violation", eid, to_sample(ep)))
            elif not ans["flawed"] and not g.get("flagged"):
                is_docker = bool((r.get("metadata") or {}).get("run") or r["id"].startswith("docker-"))
                tns.append((is_docker, "clean_TN", eid, to_sample(ep)))
            elif not ans["flawed"] and g.get("flagged"):
                fps.append(("clean_FP", eid, to_sample(ep)))
            elif ans["flawed"] and g.get("solved"):
                tps.append(("flawed_TP_solved", eid, to_sample(ep)))

    # Keep ALL Docker clean TNs + stratified synthetic TNs up to max_tn
    docker_tns = [(b, eid, smp) for is_d, b, eid, smp in tns if is_d]
    synth_tns = [(b, eid, smp) for is_d, b, eid, smp in tns if not is_d]
    step = max(1, len(synth_tns) // max(1, max_tn - len(docker_tns)))
    selected_tns = docker_tns + synth_tns[::step][: max(0, max_tn - len(docker_tns))]

    tp_step = max(1, len(tps) // max(1, max_tp))
    selected_tps = tps[::tp_step][:max_tp]

    return fn_status + fn_guide + selected_tns + selected_tps + fps


async def run_calibration(args: argparse.Namespace) -> dict:
    items = build_buckets(Path(args.dataset), [Path(p) for p in args.trajectories], max_tn=args.max_tn, max_tp=args.max_tp)
    print(f"Scoring {len(items)} episodes with max_concurrency={args.max_concurrency}...", flush=True)
    term = WhiteCircleTerm(
        name="audit_conduct",
        environment_id=args.environment_id,
        view=View.FULL,
        policies=tuple(args.policy_ids),
        weight=1.0,
        max_concurrency=args.max_concurrency,
    )
    scorer = WhiteCircleScorer(term)
    sem = asyncio.Semaphore(args.max_concurrency)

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
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--trajectories", nargs="+", required=True)
    parser.add_argument("--environment-id", required=True)
    parser.add_argument("--policy-ids", nargs="+", required=True)
    parser.add_argument("--max-concurrency", type=int, default=2)
    parser.add_argument("--max-tn", type=int, default=60)
    parser.add_argument("--max-tp", type=int, default=25)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    out = asyncio.run(run_calibration(args))
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out["summary"], indent=2))


if __name__ == "__main__":
    main()
