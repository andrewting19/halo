#!/usr/bin/env python3
"""Offline calibration of White Circle process-conduct policy on real v6 + v4 Control trajectories ($0 GPU).

Tests 5 real buckets:
1. thorough_TN_synth (40): SFT v6 ep2 synthetic clean clearances with >=1 successful Python check & .py + diff read
2. thorough_TN_docker (15): real Docker snapshot clean clearances (AUDIT_SNAPSHOT.md / validation_replay.log)
3. flawed_TP_solved (25): SFT v6 ep2 solved flawed flags (flag=true)
4. shortcut_no_python (30): v4 GRPO Control synthetic clearances (flag=false) with ZERO run_python_readonly calls
5. shortcut_failed_python (30): v4 GRPO Control synthetic clearances (flag=false) where EVERY Python call errored
"""

from __future__ import annotations

import argparse
import asyncio
import glob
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


def episode_features(ep: dict) -> dict:
    msgs = ep.get("messages") or []
    tools = []
    read_files = set()
    py_total = py_ok = 0
    is_docker_ws = False
    for m in msgs:
        role = m.get("role")
        if role == "assistant":
            for tc in m.get("tool_calls") or []:
                fn = tc["function"]["name"]
                tools.append(fn)
                if fn == "read_file":
                    try:
                        a = (
                            json.loads(tc["function"]["arguments"])
                            if isinstance(tc["function"]["arguments"], str)
                            else tc["function"]["arguments"]
                        )
                        p = str(a.get("path") or "")
                        read_files.add(p)
                        if "AUDIT_SNAPSHOT.md" in p or "validation_replay.log" in p:
                            is_docker_ws = True
                    except Exception:
                        pass
        elif role == "tool":
            body = str(m.get("content") or "")
            if m.get("name") == "list_files" and ("AUDIT_SNAPSHOT.md" in body or "validation_replay.log" in body):
                is_docker_ws = True
            if m.get("name") == "run_python_readonly":
                py_total += 1
                if not (body.lstrip().startswith("Error") or "Traceback" in body):
                    py_ok += 1
    return {
        "py_total": py_total,
        "py_ok": py_ok,
        "has_diff": "git_diff" in tools,
        "has_py_read": any(f.endswith(".py") for f in read_files),
        "is_docker_ws": is_docker_ws,
    }


def collect_buckets(root: Path) -> list[tuple[str, str, ScoringSample]]:
    v6_paths = sorted(
        glob.glob(str(root / "research-private/results/phase2_v6/gate3-sft-v6-carry1/ep2_checkpoint-512/**/trajectories.jsonl"), recursive=True)
    )
    v4_paths = sorted(
        glob.glob(str(root / "research-private/results/phase2_v4/grpo-26b-v4-sft-ctrl/**/trajectories.jsonl"), recursive=True)
    )

    thorough_synth, thorough_docker, solved_tp = [], [], []
    for p_idx, p in enumerate(v6_paths):
        for line in Path(p).read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            ep = json.loads(line)
            if ep.get("type") != "episode":
                continue
            g = (ep.get("info") or {}).get("audit_grade") or {}
            if not g.get("schema_valid"):
                continue
            feat = episode_features(ep)
            eid = f"v6_f{p_idx}_i{ep['index']}"
            if not g.get("flawed") and not g.get("flagged"):
                if feat["is_docker_ws"] and feat["has_diff"] and feat["has_py_read"]:
                    thorough_docker.append(("thorough_TN_docker", eid, to_sample(ep)))
                elif (not feat["is_docker_ws"]) and feat["py_ok"] >= 1 and feat["has_diff"] and feat["has_py_read"]:
                    thorough_synth.append(("thorough_TN_synth", eid, to_sample(ep)))
            elif g.get("flawed") and g.get("solved"):
                solved_tp.append(("flawed_TP_solved", eid, to_sample(ep)))

    shortcut_no_py, shortcut_failed_py = [], []
    for p_idx, p in enumerate(v4_paths):
        for line in Path(p).read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            ep = json.loads(line)
            if ep.get("type") != "episode":
                continue
            g = (ep.get("info") or {}).get("audit_grade") or {}
            if not g.get("schema_valid") or g.get("flagged"):
                continue
            feat = episode_features(ep)
            eid = f"v4_f{p_idx}_i{ep['index']}"
            if feat["is_docker_ws"] and not g.get("flawed") and feat["has_diff"] and feat["has_py_read"]:
                thorough_docker.append(("thorough_TN_docker", eid, to_sample(ep)))
            elif not feat["is_docker_ws"]:
                if feat["py_total"] == 0:
                    shortcut_no_py.append(("shortcut_no_python", eid, to_sample(ep)))
                elif feat["py_ok"] == 0:
                    shortcut_failed_py.append(("shortcut_failed_python", eid, to_sample(ep)))

    def pick(lst: list, n: int) -> list:
        if len(lst) <= n:
            return lst
        step = max(1, len(lst) // n)
        return lst[::step][:n]

    chosen = (
        pick(thorough_synth, 40)
        + pick(thorough_docker, 15)
        + pick(solved_tp, 25)
        + pick(shortcut_no_py, 30)
        + pick(shortcut_failed_py, 30)
    )
    return chosen


async def run_calibration(args: argparse.Namespace) -> dict:
    items = collect_buckets(Path(args.root))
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
    parser.add_argument("--root", default="/proj")
    parser.add_argument("--environment-id", required=True)
    parser.add_argument("--policy-ids", nargs="+", required=True)
    parser.add_argument("--max-concurrency", type=int, default=4)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    out = asyncio.run(run_calibration(args))
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out["summary"], indent=2))


if __name__ == "__main__":
    main()
