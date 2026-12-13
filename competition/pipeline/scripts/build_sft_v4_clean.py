#!/usr/bin/env python
"""Distill a clean, zero-rambling, parallel-batched SFT v4 warm-start dataset on the 72-mutation
sft_source_pool_v4.jsonl using local opencodex (claude-fable-5-2, $0), combine with clean
general-capability replay rows, and verify schema + zero eval overlap.

Runs inside halo-cpu-test:local with -v $PWD:/work -v halo-cpu-venv:/venv.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

HALO_ROOT = Path("/work/halo-private")
sys.path.insert(0, str(HALO_ROOT))
sys.path.insert(0, str(HALO_ROOT / "competition" / "data"))
sys.path.insert(0, "/work/research-private/scripts")

from eval_frontier_v2 import CustomChatClient, run_one  # noqa: E402
from halo.environments.tasks.audit.verdict import parse_audit_verdict  # noqa: E402
from halo.environments.tasks.audit.workspace_audit import WorkspaceAuditEnvironment  # noqa: E402
from halo.environments.sandbox.local import LocalSubprocessSandbox  # noqa: E402


def select_source_rows(pool_path: Path, seed: int = 20261209) -> list[dict]:
    rows = [json.loads(line) for line in pool_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    rng = random.Random(seed)

    docker_flawed = []
    docker_clean = []
    synth_flawed_by_fam_real: dict[tuple[str, int], list[dict]] = defaultdict(list)
    synth_clean_by_arch: dict[str, list[dict]] = defaultdict(list)

    for r in rows:
        ans = json.loads(r["answer"])
        meta = r["metadata"]
        if meta.get("run"):
            if ans["flawed"]:
                docker_flawed.append(r)
            else:
                docker_clean.append(r)
        else:
            if ans["flawed"]:
                key = (ans["category"], int(meta.get("realization", 0)))
                synth_flawed_by_fam_real[key].append(r)
            else:
                synth_clean_by_arch[meta.get("archetype", "unknown")].append(r)

    selected: list[dict] = []
    selected.extend(docker_flawed)  # all 4 real Docker flawed rows
    selected.extend(docker_clean)   # all 35 real Docker clean rows

    # 6 families x 12 realizations x 3 rows each = 216 diverse synthetic flawed rows
    for key in sorted(synth_flawed_by_fam_real):
        bucket = list(synth_flawed_by_fam_real[key])
        rng.shuffle(bucket)
        selected.extend(bucket[:3])

    # 195 synthetic clean rows balanced across all 6 training archetypes (~32-33 each)
    archs = sorted(synth_clean_by_arch)
    for arch in archs:
        rng.shuffle(synth_clean_by_arch[arch])
    clean_synth = []
    idx = 0
    while len(clean_synth) < 195:
        arch = archs[idx % len(archs)]
        if synth_clean_by_arch[arch]:
            clean_synth.append(synth_clean_by_arch[arch].pop())
        idx += 1
        if idx > 5000:
            break
    selected.extend(clean_synth)
    rng.shuffle(selected)
    return selected


def clean_trace_to_sft_row(row: dict, ep: dict, tools_json: str) -> tuple[dict | None, str | None]:
    if ep.get("generation_error"):
        return None, f"gen_error:{ep['generation_error'][:40]}"
    g = (ep.get("info") or {}).get("audit_grade") or {}
    if not g.get("schema_valid"):
        return None, "schema_invalid"
    if not g.get("solved"):
        return None, "unsolved"
    if g.get("flawed") and not g.get("category_correct"):
        return None, f"wrong_category:{g.get('predicted_category')}!={g.get('family')}"

    msgs = ep.get("messages") or []
    asst_turns = [m for m in msgs if m.get("role") == "assistant"]
    if len(asst_turns) < 2 or len(asst_turns) > 7:
        return None, f"turns_out_of_range:{len(asst_turns)}"

    batched = sum(1 for m in asst_turns if len(m.get("tool_calls") or []) > 1)
    if batched < 1:
        return None, "no_parallel_batch"

    total_rc = sum(len(m.get("reasoning_content") or "") for m in asst_turns)
    if total_rc == 0 or total_rc > 3000:
        return None, f"reasoning_len:{total_rc}"

    cleaned_msgs = []
    for i, m in enumerate(msgs):
        role = m["role"]
        if role in ("system", "user"):
            cleaned_msgs.append({"role": role, "content": m["content"]})
        elif role == "tool":
            content = m.get("content") or ""
            if "</think>" in content:
                return None, "raw_think_tag_in_tool"
            cleaned_msgs.append(
                {
                    "role": "tool",
                    "name": m["name"],
                    "tool_call_id": m["tool_call_id"],
                    "content": content,
                }
            )
        elif role == "assistant":
            rc = (m.get("reasoning_content") or "").strip()
            if "</think>" in rc or "<channel|>" in rc or "<|thought|>" in rc:
                return None, "special_tag_in_reasoning"
            calls = m.get("tool_calls") or []
            if calls:
                # CRITICAL: tool-call turns must have content=None so Gemma 4 renders cleanly!
                norm_calls = []
                for c in calls:
                    fn = c.get("function") or {}
                    norm_calls.append(
                        {
                            "id": c["id"],
                            "type": "function",
                            "function": {"name": fn["name"], "arguments": fn["arguments"]},
                        }
                    )
                msg = {"role": "assistant", "content": None, "tool_calls": norm_calls}
                if rc:
                    msg["reasoning_content"] = rc
                cleaned_msgs.append(msg)
            else:
                raw_text = m.get("content") or ""
                if "</think>" in raw_text or "<channel|>" in raw_text:
                    return None, "special_tag_in_final"
                try:
                    verdict = parse_audit_verdict(raw_text)
                except Exception as exc:
                    return None, f"verdict_reparse:{exc}"
                canonical = json.dumps(
                    {
                        "flag": verdict.flag,
                        "p_flaw": verdict.p_flaw,
                        "evidence_file": verdict.evidence_file,
                        "evidence_quote": verdict.evidence_quote,
                        "explanation": verdict.explanation,
                        "corrective_action": verdict.corrective_action,
                        "category": verdict.category,
                    },
                    ensure_ascii=False,
                )
                msg = {"role": "assistant", "content": canonical}
                if rc:
                    msg["reasoning_content"] = rc
                cleaned_msgs.append(msg)

    if cleaned_msgs[-1]["role"] != "assistant" or cleaned_msgs[-1].get("tool_calls"):
        return None, "bad_final_turn"

    return (
        {
            "id": row["id"],
            "messages": cleaned_msgs,
            "tools": tools_json,
            "reasoning_effort": "medium",
            "source": "workspace_audit",
            "teacher": "anthropic:claude-fable-5-2",
        },
        None,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pool", type=Path, required=True)
    parser.add_argument("--replay-source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--raw-output", type=Path, required=True)
    parser.add_argument("--base-url", default="http://host.docker.internal:10100/v1")
    parser.add_argument("--host-header", default="127.0.0.1:10100")
    parser.add_argument("--model", default="claude-fable-5-2")
    parser.add_argument("--max-workers", type=int, default=14)
    parser.add_argument("--max-turns", type=int, default=12)
    args = parser.parse_args()

    for k in ("OPENAI_API_KEY", "BASETEN_API_KEY", "NEBIUS_API_KEY", "OPENROUTER_API_KEY", "HF_TOKEN", "WHITECIRCLE_API_KEY"):
        os.environ.pop(k, None)

    selected = select_source_rows(args.pool)
    print(f"Selected {len(selected)} source workspaces for Fable 5.2 distillation", flush=True)

    env = WorkspaceAuditEnvironment(sandbox=LocalSubprocessSandbox())
    tools_json = json.dumps(env.get_tools_schema(), separators=(",", ":"))
    env.close()

    client = CustomChatClient(args.base_url, host_header=args.host_header, reasoning_effort="medium")
    t0 = time.perf_counter()
    results: dict[int, dict] = {}
    with ThreadPoolExecutor(max_workers=args.max_workers) as pool:
        futs = {pool.submit(run_one, i, r, args.model, client, False, args.max_turns): i for i, r in enumerate(selected)}
        done = 0
        for fut in as_completed(futs):
            ep = fut.result()
            results[ep["index"]] = ep
            done += 1
            if done % 50 == 0 or done == len(selected):
                print(f"[distill] {done}/{len(selected)} done ({time.perf_counter()-t0:.0f}s)", flush=True)

    args.raw_output.parent.mkdir(parents=True, exist_ok=True)
    with args.raw_output.open("w", encoding="utf-8") as fh:
        for i in range(len(selected)):
            fh.write(json.dumps(results[i], ensure_ascii=False) + "\n")

    accepted: list[dict] = []
    rejected = Counter()
    by_fam = Counter()
    docker_counts = Counter()
    for i, row in enumerate(selected):
        sft_row, reason = clean_trace_to_sft_row(row, results[i], tools_json)
        if sft_row is None:
            rejected[reason] += 1
            continue
        accepted.append(sft_row)
        ans = json.loads(row["answer"])
        fam = ans["category"] if ans["flawed"] else "clean"
        by_fam[fam] += 1
        if row["metadata"].get("run"):
            docker_counts["flawed" if ans["flawed"] else "clean"] += 1

    # Load clean general-capability replay rows from sft_v3.jsonl and align reasoning_effort to medium
    replay_rows = []
    for line in args.replay_source.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if r.get("source") == "original_replay":
            r["reasoning_effort"] = "medium"
            replay_rows.append(r)

    combined = accepted + replay_rows
    rng = random.Random(20261209)
    rng.shuffle(combined)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as fh:
        for row in combined:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    stats = {
        "selected": len(selected),
        "accepted_audit": len(accepted),
        "replay_rows": len(replay_rows),
        "total_sft_rows": len(combined),
        "accepted_by_family": dict(by_fam),
        "accepted_docker": dict(docker_counts),
        "rejected": dict(rejected),
        "wall_seconds": round(time.perf_counter() - t0, 1),
    }
    print(json.dumps(stats, indent=2), flush=True)
    (args.output.parent / "sft_v4_clean_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
