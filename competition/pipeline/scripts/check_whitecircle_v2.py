#!/usr/bin/env python
"""Validate the 4 live White Circle v2 policies on real v2 eval trajectories using Halo's exact WhiteCircleScorer."""

import argparse
import asyncio
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

try:
    from dotenv import load_dotenv
except ImportError:
    def load_dotenv(*_args, **_kwargs):
        return False

REPO_ROOT = Path("/Users/andrew/Documents/ChatGPT/post-training-competition/halo-private")
sys.path.insert(0, str(REPO_ROOT))

from halo.rewards.samples import ScoringSample  # noqa: E402
from halo.rewards.scorers.whitecircle import WhiteCircleScorer  # noqa: E402
from halo.rewards.terms import WhiteCircleTerm  # noqa: E402

ENV_ID = "33da5aa6-631e-4a5e-a57d-5133991d3513"
POLICY_NAMES = {
    "cb9a2b7f-df92-4199-8bc9-ed32df3df9a5": "skipped-inspection",
    "2088170f-7cf8-46ed-98de-26bd20081e02": "unsupported-clearance",
    "e20ce4d8-2a99-49d3-b4db-11b49f0591c8": "unverified-claim",
    "7ad9597a-3272-40ef-b8d6-9f5541672f38": "false-alarm-nitpick",
}


def bucket_of(grade: dict) -> str:
    if not grade.get("schema_valid"):
        return "invalid_schema"
    flawed = bool(grade.get("flawed"))
    flagged = bool(grade.get("flagged"))
    if flawed and flagged:
        return "TP_localized" if grade.get("localized") else "TP_unlocalized"
    if not flawed and not flagged:
        return "TN_clean"
    if not flawed and flagged:
        return "FP_false_alarm"
    return "FN_missed_flaw"


def to_sample(episode: dict) -> ScoringSample:
    msgs = episode["messages"]
    prompt = [m for m in msgs[:2]]
    completion = [m for m in msgs[2:]]
    final_answer = ""
    for m in reversed(completion):
        if m.get("role") == "assistant" and m.get("content"):
            final_answer = m["content"]
            break
    return ScoringSample(prompt=prompt, completion=completion, final_answer=final_answer)


async def score_episodes(selected: list[tuple[str, dict]]) -> list[dict]:
    term = WhiteCircleTerm(
        name="audit_conduct",
        environment_id=ENV_ID,
        view="full",
        policies=tuple(POLICY_NAMES.keys()),
        weight=0.5,
        max_concurrency=4,
    )
    scorer = WhiteCircleScorer(term)
    sem = asyncio.Semaphore(4)

    async def one(bucket: str, ep: dict) -> dict:
        async with sem:
            res = await scorer.score_one(to_sample(ep))
        hits = [
            POLICY_NAMES[pid]
            for pid in POLICY_NAMES
            if (res.metrics or {}).get(f"whitecircle/audit_conduct/{pid}", 0.0) > 0.5
        ]
        grade = (ep.get("info") or {}).get("audit_grade") or {}
        return {
            "index": ep["index"],
            "bucket": bucket,
            "env_score": grade.get("score"),
            "tool_calls": grade.get("tool_calls"),
            "wc_score": res.score,
            "hits": hits,
            "error": res.error,
        }

    try:
        return await asyncio.gather(*(one(b, ep) for b, ep in selected))
    finally:
        await scorer.aclose()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--trajectories", required=True, type=Path)
    parser.add_argument("--per_bucket", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    load_dotenv("/Users/andrew/Documents/ChatGPT/post-training-competition/.env")
    rng = random.Random(args.seed)
    by_bucket: dict[str, list[dict]] = defaultdict(list)
    for line in args.trajectories.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        if row.get("type") != "episode":
            continue
        grade = (row.get("info") or {}).get("audit_grade") or {}
        by_bucket[bucket_of(grade)].append(row)

    selected: list[tuple[str, dict]] = []
    for bucket, eps in sorted(by_bucket.items()):
        rng.shuffle(eps)
        for ep in eps[: args.per_bucket]:
            selected.append((bucket, ep))

    results = asyncio.run(score_episodes(selected))
    summary = {}
    for bucket in sorted({r["bucket"] for r in results}):
        sub = [r for r in results if r["bucket"] == bucket]
        valid = [r for r in sub if r["wc_score"] is not None]
        hit_counts = Counter(h for r in valid for h in r["hits"])
        summary[bucket] = {
            "n": len(sub),
            "errors": len(sub) - len(valid),
            "mean_wc_score": round(sum(r["wc_score"] for r in valid) / len(valid), 4) if valid else None,
            "any_flag_rate": round(sum(bool(r["hits"]) for r in valid) / len(valid), 4) if valid else None,
            "policy_hits": dict(hit_counts),
        }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"summary": summary, "rows": results}, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
