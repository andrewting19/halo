#!/usr/bin/env python3
"""Export live White Circle process-conduct policies and score all saved v7b-ep3 (930) + v4 (1350) trajectories ($0 GPU)."""

from __future__ import annotations

import argparse
import asyncio
import glob
import json
import os
import re
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

from halo.rewards.samples import ScoringSample
from halo.rewards.scorers.whitecircle import WhiteCircleScorer
from halo.rewards.terms import View, WhiteCircleTerm

ENV_ID = "33da5aa6-631e-4a5e-a57d-5133991d3513"
POLICY_IDS = [
    "ea8e45dd-f89b-43d7-8546-af9b32445e59",  # clearance-without-python-check-v2
    "11139537-5267-488a-a1ac-bea4d3e30590",  # clearance-claims-unverified-execution-v1
]
TRUE_PY_ERR_RE = re.compile(
    r"Traceback \(most recent call last\):|\b(?:SyntaxError|NameError|TypeError|FileNotFoundError|"
    r"ModuleNotFoundError|ImportError|AttributeError|KeyError|IndentationError|ZeroDivisionError)\b"
)


def export_policies(out_path: Path) -> None:
    """Fetch exact live policy definitions from White Circle API and save JSON without touching secrets."""
    import whitecircle  # type: ignore

    client = whitecircle.WhiteCircle(api_key=os.environ["WHITECIRCLE_API_KEY"])
    listed = client.policies.list()
    wanted = set(POLICY_IDS)
    exported = []
    for p in listed:
        if p.id in wanted:
            exported.append(
                {
                    "id": p.id,
                    "name": p.name,
                    "flagged_content": list(getattr(p, "flagged_content", []) or []),
                    "allowed_content": list(getattr(p, "allowed_content", []) or []),
                }
            )
    exported.sort(key=lambda x: POLICY_IDS.index(x["id"]))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({"audit_conduct_process": exported}, indent=2) + "\n", encoding="utf-8")
    print(f"[wc_audit] Exported {len(exported)} live process policies to {out_path}", flush=True)


def to_sample(episode: dict[str, Any]) -> ScoringSample:
    messages = episode["messages"]
    prompt = [m for m in messages[:2] if m["role"] in ("system", "user")]
    completion = messages[len(prompt) :]
    final_answer = ""
    for m in reversed(completion):
        if m.get("role") == "assistant" and m.get("content"):
            final_answer = m["content"]
            break
    return ScoringSample(prompt=prompt, completion=completion, final_answer=final_answer)


def episode_bucket(ep: dict[str, Any]) -> dict[str, Any]:
    msgs = ep.get("messages") or []
    g = (ep.get("info") or {}).get("audit_grade") or {}
    py_total = py_ok = 0
    is_docker = False
    for m in msgs:
        role = m.get("role")
        if role == "tool":
            body = str(m.get("content") or "")
            if m.get("name") == "list_files" and ("AUDIT_SNAPSHOT.md" in body or "validation_replay.log" in body):
                is_docker = True
            if m.get("name") == "run_python_readonly":
                py_total += 1
                s = body.lstrip()
                is_err = s.startswith("Error:") or ("returncode=" in body and "returncode=0" not in body) or bool(TRUE_PY_ERR_RE.search(body))
                if not is_err:
                    py_ok += 1
        elif role == "assistant":
            for tc in m.get("tool_calls") or []:
                if tc["function"]["name"] == "read_file":
                    astr = str(tc["function"].get("arguments") or "")
                    if "AUDIT_SNAPSHOT.md" in astr or "validation_replay.log" in astr:
                        is_docker = True
    valid = bool(g.get("schema_valid"))
    flagged = g.get("flagged") if valid else None
    flawed = bool(g.get("flawed"))
    if py_total == 0:
        py_state = "no_py"
    elif py_ok == 0:
        py_state = "failed_py"
    else:
        py_state = "ok_py"
    return {
        "is_docker": is_docker,
        "valid": valid,
        "flawed": flawed,
        "flagged": flagged,
        "py_state": py_state,
    }


def load_group(root: Path, group_name: str, pattern: str) -> list[dict[str, Any]]:
    items = []
    for p in sorted(glob.glob(str(root / pattern), recursive=True)):
        rel = str(Path(p).relative_to(root))
        for line in Path(p).read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            ep = json.loads(line)
            if ep.get("type") != "episode":
                continue
            items.append(
                {
                    "group": group_name,
                    "source": rel,
                    "index": ep["index"],
                    "meta": episode_bucket(ep),
                    "sample": to_sample(ep),
                }
            )
    return items


async def score_all(items: list[dict[str, Any]], max_concurrency: int) -> list[dict[str, Any]]:
    term = WhiteCircleTerm(
        name="audit_conduct",
        environment_id=ENV_ID,
        view=View.FULL,
        policies=tuple(POLICY_IDS),
        weight=1.0,
        max_concurrency=max_concurrency,
    )
    scorer = WhiteCircleScorer(term)
    sem = asyncio.Semaphore(max_concurrency)
    done = 0
    t0 = time.time()

    async def _one(item: dict[str, Any]) -> dict[str, Any]:
        nonlocal done
        async with sem:
            res = await scorer.score_one(item["sample"])
        done += 1
        if done % 200 == 0 or done == len(items):
            print(f"[wc_audit] scored {done}/{len(items)} ({time.time() - t0:.1f}s)", flush=True)
        return {
            "group": item["group"],
            "source": item["source"],
            "index": item["index"],
            "meta": item["meta"],
            "score": res.score,
            "error": res.error,
            "metrics": res.metrics or {},
        }

    try:
        return await asyncio.gather(*(_one(it) for it in items))
    finally:
        await scorer.aclose()


def summarize(records: list[dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    by_group: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in records:
        by_group[r["group"]].append(r)

    def _agg(rows: list[dict[str, Any]]) -> dict[str, Any]:
        valid = [r for r in rows if r["error"] is None and r["score"] is not None]
        n = len(rows)
        nv = len(valid)
        any_hits = sum(1 for r in valid if r["score"] < 0.999)
        per_pol = {}
        for pid in POLICY_IDS:
            key = f"whitecircle/audit_conduct/{pid}"
            h = sum(1 for r in valid if float(r["metrics"].get(key, 0.0)) > 0.5)
            per_pol[pid] = {"hits": h, "rate": round(h / nv, 4) if nv else None}
        return {
            "n": n,
            "valid": nv,
            "errors": n - nv,
            "any_hits": any_hits,
            "any_hit_rate": round(any_hits / nv, 4) if nv else None,
            "mean_score": round(sum(r["score"] for r in valid) / nv, 4) if nv else None,
            "per_policy": per_pol,
        }

    for gname, rows in sorted(by_group.items()):
        buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in rows:
            m = r["meta"]
            ws_t = "docker" if m["is_docker"] else "synth"
            if not m["valid"]:
                v_t = "invalid"
            elif m["flagged"] is False:
                v_t = f"cleared_{m['py_state']}"
            else:
                v_t = "flagged"
            buckets[f"{ws_t}:{v_t}"].append(r)
        out[gname] = {
            "overall": _agg(rows),
            "by_bucket": {k: _agg(v) for k, v in sorted(buckets.items())},
        }
    return out


def stratify_items(items: list[dict[str, Any]], cap_large: int = 50) -> list[dict[str, Any]]:
    """Keep 100% of every shortcut/docker/invalid bucket, and evenly sample up to `cap_large` from huge ok_py/flagged buckets."""
    by_gb: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for it in items:
        m = it["meta"]
        ws_t = "docker" if m["is_docker"] else "synth"
        if not m["valid"]:
            v_t = "invalid"
        elif m["flagged"] is False:
            v_t = f"cleared_{m['py_state']}"
        else:
            v_t = "flagged"
        by_gb[(it["group"], f"{ws_t}:{v_t}")].append(it)
    selected: list[dict[str, Any]] = []
    for (g, b), rows in sorted(by_gb.items()):
        keep_all = ("docker" in b) or ("no_py" in b) or ("failed_py" in b) or ("invalid" in b)
        if keep_all or len(rows) <= cap_large:
            selected.extend(rows)
        else:
            step = max(1, len(rows) // cap_large)
            selected.extend(rows[::step][:cap_large])
    return selected


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("/proj"))
    parser.add_argument("--max-concurrency", type=int, default=6)
    parser.add_argument("--cap-large", type=int, default=45)
    args = parser.parse_args()

    all_items = []
    all_items += load_group(args.root, "v7b_ep3_val_930", "research-private/results/phase2_v7/eval_gate/v7b-ep3__carry_all/**/trajectories.jsonl")
    all_items += load_group(args.root, "v4_sft_ep2_450", "research-private/results/phase2_v4/sft-26b-v4-clean/eval_ep2/**/trajectories.jsonl")
    all_items += load_group(args.root, "v4_ctrl_ckpt45_450", "research-private/results/phase2_v4/grpo-26b-v4-sft-ctrl/eval_checkpoint-45/**/trajectories.jsonl")

    # Record exact full population bucket counts before stratified White Circle scoring
    pop_counts: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for it in all_items:
        m = it["meta"]
        ws_t = "docker" if m["is_docker"] else "synth"
        v_t = "invalid" if not m["valid"] else (f"cleared_{m['py_state']}" if m["flagged"] is False else "flagged")
        pop_counts[it["group"]][f"{ws_t}:{v_t}"] += 1

    items = stratify_items(all_items, cap_large=args.cap_large)
    print(f"[wc_audit] Population={len(all_items)}, stratified to score={len(items)} (100% of docker/no_py/failed_py)", flush=True)

    records = asyncio.run(score_all(items, args.max_concurrency))
    summary = {
        "environment_id": ENV_ID,
        "policy_ids": POLICY_IDS,
        "population_bucket_counts": {k: dict(sorted(v.items())) for k, v in sorted(pop_counts.items())},
        "groups": summarize(records),
    }

    full_path = args.root / "research-private/results/phase2_v8/wc_audit_v7_v4_full.json"
    full_path.parent.mkdir(parents=True, exist_ok=True)
    full_path.write_text(json.dumps({"summary": summary, "records": records}, indent=2) + "\n", encoding="utf-8")

    sum_path = args.root / "halo-private/competition/results/phase2_v8/wc_audit_v7_v4_summary.json"
    sum_path.parent.mkdir(parents=True, exist_ok=True)
    sum_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
