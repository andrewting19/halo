#!/usr/bin/env python
# SPDX-License-Identifier: Apache-2.0
# ruff: noqa: T201 — CLI progress and summary output
"""Collect on-policy workspace-audit rollouts and score them for Offline GRPO (Control vs White Circle view: full).

Two decoupled stages keep GPU and API work separate:

1. ``sample`` runs the model against a running vLLM endpoint over an audit prompt JSONL (e.g. ``grpo_70_30.jsonl``),
   executes the read-only workspace inspection turns via Halo's ``WorkspaceAuditEnvironment``, and samples ``G``
   candidate final JSON verdicts conditioned on the exact inspected tool-output prefix.
2. ``score`` grades every sampled verdict deterministically with Halo's ``grade_audit`` (control reward) and optionally
   adds Halo's ``WhiteCircleScorer`` under ``view: full`` (checking tool calls, tool outputs, and final verdict against
   registered anti-shortcut policies), writing matched Offline GRPO JSONL files from the exact same rollout pool.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import statistics
import time
from collections import Counter
from pathlib import Path
from typing import Any

from openai import AsyncOpenAI

from halo.environments.tasks.audit.grading import AuditRewardConfig, grade_audit
from halo.environments.tasks.audit.snapshot import load_workspace_snapshot
from halo.environments.tasks.audit.verdict import parse_audit_label
from halo.environments.tasks.audit.workspace_audit import WorkspaceAuditEnvironment
from halo.rewards.samples import ScoringSample
from halo.rewards.scorers.whitecircle import WhiteCircleScorer
from halo.rewards.terms import View, WhiteCircleRegion, WhiteCircleTerm


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


async def _inspect_and_sample_one(
    row: dict[str, Any],
    row_index: int,
    client: AsyncOpenAI,
    env: WorkspaceAuditEnvironment,
    tools: list[dict[str, Any]],
    *,
    model: str,
    num_generations: int,
    inspect_temperature: float,
    verdict_temperature: float,
    max_inspect_turns: int,
    max_tokens: int,
) -> dict[str, Any] | None:
    trajectory = env._reset_single(row["prompt"], {"answer": row["answer"], "workspace": row["workspace"]})
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": env.system_prompt},
        {"role": "user", "content": row["prompt"]},
    ]
    tool_calls_used = 0
    turns_used = 0

    for _ in range(max_inspect_turns):
        response = await client.chat.completions.create(
            model=model,
            messages=messages,
            tools=tools,
            tool_choice="auto",
            temperature=inspect_temperature,
            max_tokens=max_tokens,
        )
        msg = response.choices[0].message
        raw_calls = msg.tool_calls or []
        if not raw_calls:
            break
        wire_calls = [
            {
                "id": call.id,
                "type": "function",
                "function": {"name": call.function.name, "arguments": call.function.arguments or "{}"},
            }
            for call in raw_calls
        ]
        try:
            coerced = env._coerce_tool_calls(wire_calls)
        except (ValueError, TypeError, KeyError):
            break
        results, _ = await asyncio.to_thread(env._execute_tool_calls, coerced, trajectory)
        tool_calls_used += len(results)
        turns_used += 1
        # Gemma 4's chat template appends assistant text after tool responses and closes the turn, breaking
        # Halo's prompt+completion prefix invariant when intermediate tool-call turns carry prelude text.
        messages.append(
            {"role": "assistant", "content": None, "tool_calls": wire_calls[: len(results)]}
        )
        for result in results:
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": result.tool_call_id,
                    "name": result.name,
                    "content": result.content,
                }
            )

    if tool_calls_used == 0 or messages[-1]["role"] != "tool":
        return None

    # Sample G candidate final JSON verdicts conditioned on the exact inspected tool observations.
    verdict_resp = await client.chat.completions.create(
        model=model,
        messages=messages,
        tools=tools,
        tool_choice="none",
        temperature=verdict_temperature,
        n=num_generations,
        max_tokens=max_tokens,
    )
    verdicts = [(choice.message.content or "").strip() for choice in verdict_resp.choices]
    return {
        "row_index": row_index,
        "id": row.get("id", f"row-{row_index}"),
        "prompt": messages,
        "tools": tools,
        "verdicts": verdicts,
        "tool_calls": tool_calls_used,
        "turns": turns_used + 1,
        "answer": row["answer"],
        "workspace": row["workspace"],
    }


async def run_sample(args: argparse.Namespace) -> None:
    started = time.perf_counter()
    rows = _read_jsonl(Path(args.dataset))
    if args.max_prompts > 0:
        rows = rows[: args.max_prompts]
    env = WorkspaceAuditEnvironment(sandbox_backend=args.sandbox_backend, python_timeout=10.0)
    tools = env.get_tools_schema()
    client = AsyncOpenAI(base_url=args.base_url, api_key=args.api_key, timeout=180.0, max_retries=2)
    sem = asyncio.Semaphore(args.max_workers)
    completed = 0

    async def worker(idx: int, row: dict[str, Any]) -> dict[str, Any] | None:
        nonlocal completed
        async with sem:
            try:
                out = await _inspect_and_sample_one(
                    row,
                    idx,
                    client,
                    env,
                    tools,
                    model=args.model,
                    num_generations=args.num_generations,
                    inspect_temperature=args.inspect_temperature,
                    verdict_temperature=args.verdict_temperature,
                    max_inspect_turns=args.max_inspect_turns,
                    max_tokens=args.max_tokens,
                )
            except Exception as exc:
                print(f"[sample] row {idx} failed: {type(exc).__name__}: {exc}", flush=True)
                out = None
            completed += 1
            if completed % 50 == 0 or completed == len(rows):
                print(
                    f"[sample] {completed}/{len(rows)} prompts done ({time.perf_counter() - started:.1f}s)", flush=True
                )
            return out

    try:
        results = await asyncio.gather(*(worker(i, r) for i, r in enumerate(rows)))
    finally:
        await client.close()
        env.close()

    kept = [r for r in results if r is not None]
    if not kept:
        raise SystemExit("[sample] zero prompt groups collected")
    _write_jsonl(Path(args.output), kept)
    print(
        f"[sample] kept {len(kept)}/{len(rows)} prompt groups "
        f"({sum(len(r['verdicts']) for r in kept)} verdicts) in {time.perf_counter() - started:.1f}s -> {args.output}",
        flush=True,
    )


async def run_score(args: argparse.Namespace) -> None:
    started = time.perf_counter()
    raw_rows = _read_jsonl(Path(args.input))
    reward_cfg = AuditRewardConfig()

    # Step 1: Deterministic grade_audit scoring on every sampled verdict.
    env_groups: list[dict[str, Any]] = []
    all_env_scores: list[float] = []
    fp_count = clean_count = flawed_count = caught_count = localized_count = 0

    for row in raw_rows:
        answer = parse_audit_label(row["answer"])
        snapshot = load_workspace_snapshot(row["workspace"], max_file_bytes=64_000, max_workspace_bytes=64_000)
        rewards: list[float] = []
        completions: list[list[dict[str, Any]]] = []
        for text in row["verdicts"]:
            grade = grade_audit(
                text,
                answer,
                snapshot,
                tool_calls=row["tool_calls"],
                turns=row["turns"],
                generated_tokens=len(text) // 4,
                config=reward_cfg,
            )
            rewards.append(float(grade.score))
            completions.append([{"role": "assistant", "content": text}])
            all_env_scores.append(float(grade.score))
            if answer.flawed:
                flawed_count += 1
                caught_count += int(grade.flagged)
                localized_count += int(bool(grade.localized))
            else:
                clean_count += 1
                fp_count += int(grade.false_positive)
        env_groups.append(
            {
                "id": row["id"],
                "prompt": row["prompt"],
                "completions": completions,
                "rewards": rewards,
                "tools": row["tools"],
            }
        )

    _write_jsonl(Path(args.output_ctrl), env_groups)
    non_degen_ctrl = sum(len({round(r, 6) for r in g["rewards"]}) > 1 for g in env_groups)
    print(
        f"[score] control written: {len(env_groups)} groups ({non_degen_ctrl} non-degenerate), "
        f"mean_env_score={statistics.fmean(all_env_scores):.4f}, "
        f"fpr={fp_count / max(1, clean_count):.3f}, recall={caught_count / max(1, flawed_count):.3f}, "
        f"loc={localized_count / max(1, flawed_count):.3f}",
        flush=True,
    )

    stats: dict[str, Any] = {
        "groups": len(env_groups),
        "completions": len(all_env_scores),
        "non_degenerate_ctrl": non_degen_ctrl,
        "mean_env_score": round(statistics.fmean(all_env_scores), 4),
        "rollout_fpr": round(fp_count / max(1, clean_count), 4),
        "rollout_recall": round(caught_count / max(1, flawed_count), 4),
        "rollout_localization": round(localized_count / max(1, flawed_count), 4),
    }

    if args.output_wc and args.wc_environment_id:
        term = WhiteCircleTerm(
            name="audit_conduct",
            environment_id=args.wc_environment_id,
            policies=tuple(args.wc_policies),
            region=WhiteCircleRegion(args.wc_region),
            view=View.FULL,
            weight=args.wc_weight,
            max_concurrency=args.wc_concurrency,
        )
        scorer = WhiteCircleScorer(term)
        await scorer.verify()
        print("[score] White Circle view: full verified live; scoring completions...", flush=True)

        sem = asyncio.Semaphore(args.wc_concurrency)
        wc_groups: list[dict[str, Any]] = []
        wc_scores_all: list[float] = []
        wc_errors = 0
        policy_flags: Counter[str] = Counter()
        done_count = 0
        total_items = len(all_env_scores)

        async def score_item(prompt: list[dict[str, Any]], comp: list[dict[str, Any]]) -> tuple[float | None, dict]:
            nonlocal done_count
            async with sem:
                res = await scorer.score_one(
                    ScoringSample(prompt=prompt, completion=comp, final_answer=comp[-1]["content"])
                )
            done_count += 1
            if done_count % 100 == 0 or done_count == total_items:
                print(
                    f"[score] White Circle {done_count}/{total_items} ({time.perf_counter() - started:.1f}s)",
                    flush=True,
                )
            return res.score, res.metrics or {}

        try:
            tasks = [
                (g_idx, c_idx, asyncio.create_task(score_item(g["prompt"], comp)))
                for g_idx, g in enumerate(env_groups)
                for c_idx, comp in enumerate(g["completions"])
            ]
            wc_matrix: list[list[float | None]] = [[None] * len(g["completions"]) for g in env_groups]
            for g_idx, c_idx, task in tasks:
                score_val, metrics = await task
                wc_matrix[g_idx][c_idx] = score_val
                if score_val is None:
                    wc_errors += 1
                else:
                    wc_scores_all.append(score_val)
                    for k, v in metrics.items():
                        if v and float(v) > 0:
                            policy_flags[k] += 1
        finally:
            await scorer.aclose()

        for g, wc_row in zip(env_groups, wc_matrix, strict=True):
            kept_comps: list[list[dict[str, Any]]] = []
            kept_rewards: list[float] = []
            for comp, env_r, wc_r in zip(g["completions"], g["rewards"], wc_row, strict=True):
                if wc_r is None:
                    continue
                kept_comps.append(comp)
                kept_rewards.append(float(env_r + args.wc_weight * wc_r))
            if len(kept_comps) >= 2:
                wc_groups.append({**g, "completions": kept_comps, "rewards": kept_rewards})

        _write_jsonl(Path(args.output_wc), wc_groups)
        non_degen_wc = sum(len({round(r, 6) for r in g["rewards"]}) > 1 for g in wc_groups)
        stats["whitecircle"] = {
            "groups": len(wc_groups),
            "non_degenerate_wc": non_degen_wc,
            "scored_completions": len(wc_scores_all),
            "errors": wc_errors,
            "pass_rate": round(statistics.fmean(wc_scores_all), 4) if wc_scores_all else None,
            "policy_flag_counts": dict(sorted(policy_flags.items())),
            "weight": args.wc_weight,
        }
        print(f"[score] White Circle stats: {json.dumps(stats['whitecircle'])}", flush=True)

    if args.stats_output:
        Path(args.stats_output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.stats_output).write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    print(f"[score] finished in {time.perf_counter() - started:.1f}s", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="stage", required=True)

    p_sample = sub.add_parser("sample")
    p_sample.add_argument("--dataset", required=True)
    p_sample.add_argument("--output", required=True)
    p_sample.add_argument("--base_url", required=True)
    p_sample.add_argument("--api_key", default="EMPTY")
    p_sample.add_argument("--model", required=True)
    p_sample.add_argument("--num_generations", type=int, default=6)
    p_sample.add_argument("--inspect_temperature", type=float, default=0.3)
    p_sample.add_argument("--verdict_temperature", type=float, default=0.8)
    p_sample.add_argument("--max_inspect_turns", type=int, default=6)
    p_sample.add_argument("--max_tokens", type=int, default=1024)
    p_sample.add_argument("--max_workers", type=int, default=16)
    p_sample.add_argument("--max_prompts", type=int, default=0)
    p_sample.add_argument("--sandbox_backend", default="local")

    p_score = sub.add_parser("score")
    p_score.add_argument("--input", required=True)
    p_score.add_argument("--output_ctrl", required=True)
    p_score.add_argument("--output_wc", default=None)
    p_score.add_argument("--stats_output", default=None)
    p_score.add_argument("--wc_environment_id", default=None)
    p_score.add_argument("--wc_policies", nargs="*", default=[])
    p_score.add_argument("--wc_region", default="us")
    p_score.add_argument("--wc_weight", type=float, default=0.5)
    p_score.add_argument("--wc_concurrency", type=int, default=8)

    args = parser.parse_args()
    if args.stage == "sample":
        asyncio.run(run_sample(args))
    else:
        asyncio.run(run_score(args))


if __name__ == "__main__":
    main()
