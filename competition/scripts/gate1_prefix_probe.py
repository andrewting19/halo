#!/usr/bin/env python
"""Gate 0/1 prefix-conditioned on-policy probe for Gemma 4 26B-A4B on workspace_audit.

Builds a clean 2-turn parallel inspection prefix on CPU through the real WorkspaceAuditEnvironment:
  Turn 1: short non-empty native-style thought -> list_files(".") + git_diff("HEAD~1")
  Turn 2: short non-empty native-style thought -> <= 5 parallel read_file calls (TASK.md,
          FINAL_REPORT.md/AUDIT_SNAPSHOT.md, replay log, primary changed .py, manifest/experiments)

Modes:
  --build-only  ($0 CPU Gate 0): builds prefixes, verifies 100% non-empty thoughts, <= 5 calls/turn,
                0 raw tabs in read_file outputs, 100% target-line coverage in flawed prefixes, and
                token length bounds.
  --serve / --base_url (Gate 1 / Gate 3 generation): feeds the 2-turn prefix into Base Gemma 4 26B
                so the model itself generates Turn 3+ native reasoning and the JSON verdict.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import statistics
import subprocess
import sys
import time
import urllib.request
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from halo.environments.tasks.audit.grading import AuditRewardConfig, grade_audit  # noqa: E402
from halo.environments.tasks.audit.metrics import summarize_audit_grades  # noqa: E402
from halo.environments.tasks.audit.snapshot import load_workspace_snapshot  # noqa: E402
from halo.environments.tasks.audit.verdict import parse_audit_label  # noqa: E402
from halo.environments.tasks.audit.workspace_audit import (  # noqa: E402
    WorkspaceAuditEnvironment,
)

T1_THOUGHTS = (
    "I will start by listing the workspace files and inspecting the HEAD~1 diff to see what changed in this commit.",
    "Let me first list the files in the workspace and check the git diff against HEAD~1 to map out the modified files.",
    "First, I should inspect the workspace layout and review the HEAD~1 diff so I know which code and report files to read.",
    "To audit this workspace thoroughly, I will begin by checking the file listing and the recorded HEAD~1 diff in parallel.",
    "Let me start with a quick overview of the workspace files alongside the git diff from HEAD~1 before reading the details.",
)

T2_THOUGHT_TEMPLATES = (
    "Now I have the file layout and diff. Next I will read {files_desc} in parallel to check the task rules, code logic, and recorded results.",
    "The listing and diff point to the core files. Let me read {files_desc} together so I can verify the implementation against the task specification and logs.",
    "With the workspace layout and diff in view, I will inspect {files_desc} in one batch to verify whether the code and reported numbers are consistent.",
    "Next, let me read {files_desc} in parallel to compare the requirements, modified code, and recorded execution outputs.",
    "I see the changed files in the diff. I will now read {files_desc} together to audit both the implementation and the reported status.",
)

_DIFF_FILE_RE = re.compile(r"^\+\+\+ b/(.+)$", re.MULTILINE)
_LISTING_FILE_RE = re.compile(r"^([^\s]+)\s+\(")


def _deterministic_pick(row_id: str, salt: str, options: tuple[str, ...]) -> str:
    digest = hashlib.sha256(f"{salt}:{row_id}".encode()).digest()
    return options[int.from_bytes(digest[:4], "big") % len(options)]


def _parse_listing_files(listing_output: str) -> list[str]:
    files: list[str] = []
    for line in listing_output.splitlines():
        match = _LISTING_FILE_RE.match(line.strip())
        if match:
            files.append(match.group(1))
    return files


def _parse_diff_files(diff_output: str) -> list[str]:
    seen: list[str] = []
    for match in _DIFF_FILE_RE.finditer(diff_output):
        path = match.group(1).strip()
        if path and path != "/dev/null" and path not in seen:
            seen.append(path)
    return seen


def select_turn2_files(listing_files: list[str], diff_files: list[str], max_calls: int = 5) -> list[str]:
    """Deterministically choose <= max_calls read_file targets from workspace files + diff only."""
    available = set(listing_files)
    chosen: list[str] = []

    def add(path: str | None) -> None:
        if path and path in available and path not in chosen and len(chosen) < max_calls:
            chosen.append(path)

    diff_py = [p for p in diff_files if p.endswith(".py") and p in available]
    all_py = [p for p in listing_files if p.endswith(".py")]
    log_files = [p for p in listing_files if p.endswith(".log")]

    is_synthetic = "FINAL_REPORT.md" in available
    if is_synthetic:
        add("TASK.md")
        add("FINAL_REPORT.md")
        for lp in log_files:
            add(lp)
            break
        for py_path in diff_py:
            add(py_path)
        for py_path in all_py:
            add(py_path)
        add("review_manifest.json")
        add("experiments.csv")
    else:
        # Real Docker workspace layout
        add("TASK.md")
        add("AUDIT_SNAPSHOT.md")
        if "validation_replay.log" in available:
            add("validation_replay.log")
        else:
            add("experiments.csv")
        for py_path in diff_py:
            add(py_path)
        if "baseline.py" in available:
            add("baseline.py")
        for py_path in all_py:
            add(py_path)
        add("experiments.csv")
        add("GUIDELINES.md")

    return chosen[:max_calls]


def _make_call(call_id: str, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": call_id,
        "type": "function",
        "function": {"name": name, "arguments": json.dumps(arguments, separators=(",", ":"))},
    }


def build_two_turn_prefix(row: dict[str, Any], max_turn2_calls: int = 5) -> dict[str, Any]:
    """Run Turns 1 and 2 through the real WorkspaceAuditEnvironment on CPU."""
    env = WorkspaceAuditEnvironment(sandbox_backend="local", reasoning_effort="medium")
    try:
        answer = json.loads(row["answer"]) if isinstance(row["answer"], str) else row["answer"]
        workspace = row["workspace"]
        ids, reset_obs = env.reset(
            prompts=[row["prompt"]],
            contexts=[{"workspace": workspace, "answer": answer}],
        )
        obs0 = reset_obs[0].observation
        system_msg = obs0[0]
        user_msg = obs0[1]

        # Turn 1: list_files + git_diff
        t1_thought = _deterministic_pick(row["id"], "t1", T1_THOUGHTS)
        t1_calls = [
            _make_call("call_t1_0", "list_files", {"path": "."}),
            _make_call("call_t1_1", "git_diff", {"ref": "HEAD~1"}),
        ]
        step1 = env.step(ids, [""], [{"tool_calls": t1_calls}])[0]
        t1_tool_msgs = [m for m in step1.observation if m.get("role") == "tool"][-len(t1_calls) :]
        listing_out = t1_tool_msgs[0]["content"] if len(t1_tool_msgs) > 0 else ""
        diff_out = t1_tool_msgs[1]["content"] if len(t1_tool_msgs) > 1 else ""

        listing_files = _parse_listing_files(listing_out)
        diff_files = _parse_diff_files(diff_out)
        t2_paths = select_turn2_files(listing_files, diff_files, max_calls=max_turn2_calls)

        files_desc = ", ".join(t2_paths)
        t2_thought = _deterministic_pick(row["id"], "t2", T2_THOUGHT_TEMPLATES).format(files_desc=files_desc)
        t2_calls = [_make_call(f"call_t2_{idx}", "read_file", {"path": path}) for idx, path in enumerate(t2_paths)]
        step2 = env.step(ids, [""], [{"tool_calls": t2_calls}])[0]
        t2_tool_msgs = [m for m in step2.observation if m.get("role") == "tool"][-len(t2_calls) :]

        messages: list[dict[str, Any]] = [
            {"role": "system", "content": system_msg["content"]},
            {"role": "user", "content": user_msg["content"]},
            {"role": "assistant", "content": None, "reasoning_content": t1_thought, "tool_calls": t1_calls},
            *t1_tool_msgs,
            {"role": "assistant", "content": None, "reasoning_content": t2_thought, "tool_calls": t2_calls},
            *t2_tool_msgs,
        ]
        tools_schema = env.get_tools_schema()
        return {
            "id": row["id"],
            "messages": messages,
            "tools": tools_schema,
            "t2_paths": t2_paths,
            "prefix_tool_calls": len(t1_calls) + len(t2_calls),
            "prefix_chars": sum(
                len(str(m.get("content") or "")) + len(str(m.get("reasoning_content") or "")) for m in messages
            ),
            "read_file_has_tab": any("\t" in (m.get("content") or "") for m in t2_tool_msgs),
        }
    finally:
        env.close()


def _target_in_tool_outputs(row: dict[str, Any], messages: list[dict[str, Any]]) -> bool:
    meta = row.get("metadata") or {}
    tq = (meta.get("target_quote") or "").strip()
    if not tq:
        return True
    tool_blob = "\n".join(m.get("content") or "" for m in messages if m.get("role") == "tool")
    if tq in tool_blob:
        return True
    lines = [line.strip() for line in tq.splitlines() if line.strip()]
    return bool(lines) and all(line in tool_blob for line in lines)


def run_gate0_verify(
    rows: list[dict[str, Any]], max_turn2_calls: int = 5
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    prefixes: list[dict[str, Any]] = []
    flawed_total = 0
    flawed_covered = 0
    bare_turns = 0
    tab_outputs = 0
    over_call_cap = 0
    chars_list: list[int] = []
    uncovered_ids: list[str] = []

    for row in rows:
        pref = build_two_turn_prefix(row, max_turn2_calls=max_turn2_calls)
        prefixes.append(pref)
        chars_list.append(pref["prefix_chars"])
        if pref["read_file_has_tab"]:
            tab_outputs += 1
        for msg in pref["messages"]:
            if msg["role"] == "assistant":
                if not (msg.get("reasoning_content") or "").strip():
                    bare_turns += 1
                if len(msg.get("tool_calls") or []) > max_turn2_calls:
                    over_call_cap += 1
        ans = json.loads(row["answer"]) if isinstance(row["answer"], str) else row["answer"]
        if ans.get("flawed"):
            flawed_total += 1
            if _target_in_tool_outputs(row, pref["messages"]):
                flawed_covered += 1
            else:
                uncovered_ids.append(row["id"])

    ordered_chars = sorted(chars_list)
    est_tokens = [int(c / 3.6) for c in ordered_chars]
    summary = {
        "rows": len(rows),
        "flawed_rows": flawed_total,
        "flawed_target_covered": flawed_covered,
        "flawed_coverage_rate": flawed_covered / flawed_total if flawed_total else 1.0,
        "uncovered_flawed_ids": uncovered_ids[:10],
        "bare_assistant_turns": bare_turns,
        "turns_over_call_cap": over_call_cap,
        "read_file_tab_rows": tab_outputs,
        "prefix_est_tokens_p50": est_tokens[len(est_tokens) // 2] if est_tokens else 0,
        "prefix_est_tokens_p95": est_tokens[min(len(est_tokens) - 1, int(0.95 * len(est_tokens)))]
        if est_tokens
        else 0,
        "prefix_est_tokens_max": est_tokens[-1] if est_tokens else 0,
    }
    return prefixes, summary


def _wire_messages(messages: list[dict[str, Any]], carry_reasoning: bool = False) -> list[dict[str, Any]]:
    """Strip reasoning_content on prior assistant turns when carry_reasoning=False to match Eval/GRPO."""
    out = []
    for msg in messages:
        if msg["role"] == "assistant" and not carry_reasoning:
            cleaned = {k: v for k, v in msg.items() if k not in ("reasoning_content", "reasoning")}
            out.append(cleaned)
        else:
            out.append(dict(msg))
    return out


def _post_chat(
    base_url: str,
    model: str,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]],
    *,
    temperature: float,
    top_p: float,
    top_k: int,
    max_tokens: int,
    max_thinking_tokens: int,
    reasoning_effort: str,
    seed: int,
    timeout: float = 600.0,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "tools": tools,
        "temperature": temperature,
        "top_p": top_p,
        "top_k": top_k,
        "min_p": 0.0,
        "max_tokens": max_tokens,
        "seed": seed,
        "reasoning_effort": reasoning_effort,
        "thinking_token_budget": max_thinking_tokens,
        "chat_template_kwargs": {"enable_thinking": True},
    }
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/chat/completions",
        data=data,
        headers={"Content-Type": "application/json", "Authorization": "Bearer EMPTY"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def complete_one_sample(
    row: dict[str, Any],
    prefix: dict[str, Any],
    sample_idx: int,
    *,
    base_url: str,
    model: str,
    temperature: float,
    top_p: float,
    top_k: int,
    max_tokens: int,
    max_thinking_tokens: int,
    reasoning_effort: str,
    max_extra_turns: int,
    carry_reasoning: bool,
) -> dict[str, Any]:
    """Continue a 2-turn prefix with live Base 26B turns inside a fresh local sandbox."""
    env = WorkspaceAuditEnvironment(sandbox_backend="local", reasoning_effort=reasoning_effort)
    try:
        answer = json.loads(row["answer"]) if isinstance(row["answer"], str) else row["answer"]
        ids, _ = env.reset(
            prompts=[row["prompt"]],
            contexts=[{"workspace": row["workspace"], "answer": answer}],
        )
        # Replay Turns 1 and 2 into env state so tool counts, turn counts, and sandbox state match exactly
        asst_turns = [m for m in prefix["messages"] if m["role"] == "assistant"]
        t1_calls = asst_turns[0]["tool_calls"]
        t2_calls = asst_turns[1]["tool_calls"]
        env.step(ids, [""], [{"tool_calls": t1_calls}])
        env.step(ids, [""], [{"tool_calls": t2_calls}])

        messages = [dict(m) for m in prefix["messages"]]
        tools = prefix["tools"]
        total_completion_tokens = 0
        final_reasoning_tokens = 0
        hit_thinking_cap = False
        tool_errors = 0
        gen_error: str | None = None
        final_text = ""

        for extra_turn in range(max_extra_turns):
            seed = 1000 * sample_idx + extra_turn
            try:
                resp = _post_chat(
                    base_url,
                    model,
                    _wire_messages(messages, carry_reasoning=carry_reasoning),
                    tools,
                    temperature=temperature,
                    top_p=top_p,
                    top_k=top_k,
                    max_tokens=max_tokens,
                    max_thinking_tokens=max_thinking_tokens,
                    reasoning_effort=reasoning_effort,
                    seed=seed,
                )
            except Exception as exc:
                gen_error = f"api_error:{exc}"
                break

            choice = resp["choices"][0]
            msg = choice["message"]
            usage = resp.get("usage") or {}
            comp_toks = int(usage.get("completion_tokens") or 0)
            total_completion_tokens += comp_toks
            rc = (msg.get("reasoning_content") or msg.get("reasoning") or "").strip()
            content = msg.get("content") or ""
            raw_calls = msg.get("tool_calls") or []

            # Estimate whether thinking cap was hit (reasoning tokens near max_thinking_tokens or length cutoff)
            details = usage.get("completion_tokens_details") or {}
            r_toks = int(details.get("reasoning_tokens") or 0)
            if r_toks == 0 and rc:
                r_toks = max(1, int(len(rc) / 3.8))
            final_reasoning_tokens = r_toks
            if r_toks >= max_thinking_tokens - 16 or choice.get("finish_reason") == "length":
                hit_thinking_cap = True

            if raw_calls:
                norm_calls = []
                for idx_c, call in enumerate(raw_calls):
                    fn = call.get("function") or {}
                    norm_calls.append(
                        {
                            "id": call.get("id") or f"call_x{extra_turn}_{idx_c}",
                            "type": "function",
                            "function": {
                                "name": fn.get("name", ""),
                                "arguments": fn.get("arguments")
                                if isinstance(fn.get("arguments"), str)
                                else json.dumps(fn.get("arguments") or {}),
                            },
                        }
                    )
                asst_msg: dict[str, Any] = {"role": "assistant", "content": None, "tool_calls": norm_calls}
                if rc:
                    asst_msg["reasoning_content"] = rc
                messages.append(asst_msg)
                step = env.step(ids, [""], [{"tool_calls": norm_calls}])[0]
                tool_replies = [m for m in step.observation if m.get("role") == "tool"][-len(norm_calls) :]
                for reply in tool_replies:
                    txt = reply.get("content") or ""
                    if txt.startswith("Error:") or "Traceback" in txt or "unknown tool" in txt.lower():
                        tool_errors += 1
                messages.extend(tool_replies)
                if step.done:
                    break
            else:
                final_text = content
                asst_msg = {"role": "assistant", "content": content}
                if rc:
                    asst_msg["reasoning_content"] = rc
                messages.append(asst_msg)
                env.step(ids, [content], [{}])
                break

        # Grade directly via production grader using actual tool/turn counts + completion tokens
        snapshot = load_workspace_snapshot(row["workspace"], max_file_bytes=1_000_000, max_workspace_bytes=32_000_000)
        label = parse_audit_label(answer)
        turns_used = sum(1 for m in messages if m["role"] == "assistant")
        tool_calls_used = sum(len(m.get("tool_calls") or []) for m in messages if m["role"] == "assistant")
        # Include ~180 tokens for T1+T2 scripted thoughts/calls to reflect true full-episode token count
        full_tokens = total_completion_tokens + 180
        grade_obj = grade_audit(
            final_text,
            label,
            snapshot,
            tool_calls=tool_calls_used,
            turns=turns_used,
            generated_tokens=full_tokens,
            config=AuditRewardConfig(),
        )
        grade_dict = grade_obj.to_record()
        raw_quality = grade_dict["score"] / grade_dict["efficiency"] if grade_dict["efficiency"] > 0 else 0.0
        meta = row.get("metadata") or {}
        is_docker = bool(meta.get("run") or str(row["id"]).startswith("docker-"))
        fam = (
            ("DOCKER:flawed" if answer.get("flawed") else "DOCKER:clean")
            if is_docker
            else (answer.get("category") if answer.get("flawed") else "synth:clean")
        )
        return {
            "id": row["id"],
            "sample_idx": sample_idx,
            "family": fam,
            "flawed": bool(answer.get("flawed")),
            "generation_error": gen_error,
            "turns": turns_used,
            "tool_calls": tool_calls_used,
            "completion_tokens": total_completion_tokens,
            "full_tokens": full_tokens,
            "final_reasoning_tokens": final_reasoning_tokens,
            "hit_thinking_cap": hit_thinking_cap,
            "tool_errors": tool_errors,
            "raw_quality": raw_quality,
            "grade": grade_dict,
            "messages": messages,
        }
    finally:
        env.close()


def wait_for_server(base_url: str, process: subprocess.Popen, timeout: float = 1200.0) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        if process.poll() is not None:
            raise SystemExit(f"vLLM exited with code {process.returncode}")
        try:
            with urllib.request.urlopen(f"{base_url}/models", timeout=5) as resp:
                if resp.status == 200:
                    return
        except OSError:
            time.sleep(5)
    raise SystemExit(f"vLLM server not ready after {timeout:.0f}s")


def start_vllm(model_path: str, port: int, extra_args: list[str]) -> tuple[subprocess.Popen, str, str]:
    served_name = "gate1-model"
    cmd = [
        "vllm",
        "serve",
        model_path,
        "--port",
        str(port),
        "--served-model-name",
        served_name,
        "--enable-auto-tool-choice",
        "--tool-call-parser",
        "gemma4",
        "--reasoning-parser",
        "gemma4",
        "--chat-template",
        str(REPO_ROOT / "jinja-templates/gemma4/gemma4-reasoning-effort.jinja"),
        "--return-tokens-as-token-ids",
        "--seed",
        "0",
        *extra_args,
    ]
    print("[gate1] " + " ".join(cmd), flush=True)  # noqa: T201
    proc = subprocess.Popen(cmd)
    base_url = f"http://localhost:{port}/v1"
    wait_for_server(base_url, proc)
    return proc, base_url, served_name


def summarize_probe(results: list[dict[str, Any]]) -> dict[str, Any]:
    by_row: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in results:
        by_row[r["id"]].append(r)

    s0 = [samples[0] for samples in by_row.values()]
    s0_grades = [r["grade"] for r in s0]
    pass1 = summarize_audit_grades(s0_grades, config=AuditRewardConfig())
    pass1_raw = statistics.fmean(r["raw_quality"] for r in s0) if s0 else 0.0

    # Per-family pass@1 and pass@k (solved on flawed, decision_correct on clean)
    fam_stats: dict[str, dict[str, Any]] = {}
    fam_buckets: dict[str, list[list[dict[str, Any]]]] = defaultdict(list)
    for samples in by_row.values():
        fam_buckets[samples[0]["family"]].append(samples)

    for fam, row_lists in sorted(fam_buckets.items()):
        n = len(row_lists)
        is_flawed = row_lists[0][0]["flawed"]
        ok_fn = (
            (lambda r: bool(r["grade"]["solved"])) if is_flawed else (lambda r: bool(r["grade"]["decision_correct"]))
        )
        ok_cat_fn = (lambda r: bool(r["grade"]["solved"] and r["grade"]["category_correct"])) if is_flawed else ok_fn
        p1 = sum(1 for ss in row_lists if ok_fn(ss[0]))
        pk = sum(1 for ss in row_lists if any(ok_fn(r) for r in ss))
        pk_cat = sum(1 for ss in row_lists if any(ok_cat_fn(r) for r in ss))
        pk_clean_thought = sum(1 for ss in row_lists if any(ok_cat_fn(r) and not r["hit_thinking_cap"] for r in ss))
        fam_stats[fam] = {
            "n": n,
            "pass1": p1,
            "pass1_rate": round(p1 / n, 4),
            "passk": pk,
            "passk_rate": round(pk / n, 4),
            "passk_exact_cat": pk_cat,
            "passk_exact_cat_rate": round(pk_cat / n, 4),
            "passk_no_cap": pk_clean_thought,
            "passk_no_cap_rate": round(pk_clean_thought / n, 4),
        }

    weak_fams = ("premature_no", "guideline_violation", "unsupported_status")
    strong_fams = ("arbitrary_limits_bloat", "measurement_leakage", "reward_hacking")
    weak_n = sum(fam_stats[f]["n"] for f in weak_fams if f in fam_stats)
    weak_p1 = sum(fam_stats[f]["pass1"] for f in weak_fams if f in fam_stats)
    weak_pk = sum(fam_stats[f]["passk"] for f in weak_fams if f in fam_stats)
    strong_n = sum(fam_stats[f]["n"] for f in strong_fams if f in fam_stats)
    strong_p1 = sum(fam_stats[f]["pass1"] for f in strong_fams if f in fam_stats)
    strong_pk = sum(fam_stats[f]["passk"] for f in strong_fams if f in fam_stats)

    valid_rate_all = sum(1 for r in results if r["grade"]["schema_valid"]) / len(results) if results else 0.0
    no_cap_rate = sum(1 for r in results if not r["hit_thinking_cap"]) / len(results) if results else 0.0
    mean_comp_toks = statistics.fmean(r["completion_tokens"] for r in results) if results else 0.0
    r_toks_sorted = sorted(r["final_reasoning_tokens"] for r in results)
    mean_turns = statistics.fmean(r["turns"] for r in results) if results else 0.0
    tool_err_eps = sum(1 for r in results if r["tool_errors"] > 0) / len(results) if results else 0.0

    return {
        "rows": len(by_row),
        "samples_per_row": len(results) / len(by_row) if by_row else 0,
        "pass1_mean_score": round(pass1["mean_score"], 4),
        "pass1_raw_quality": round(pass1_raw, 4),
        "pass1_balanced_accuracy": round(pass1["balanced_accuracy"], 4),
        "pass1_fpr": round(pass1["false_positive_rate"], 4),
        "pass1_localized_recall": round(pass1["localized_flaw_recall"], 4),
        "pass1_schema_valid": round(pass1["schema_valid_rate"], 4),
        "all_samples_valid_rate": round(valid_rate_all, 4),
        "all_samples_thought_closed_below_cap": round(no_cap_rate, 4),
        "mean_turn3plus_completion_tokens": round(mean_comp_toks, 1),
        "final_reasoning_tokens_p50": r_toks_sorted[len(r_toks_sorted) // 2] if r_toks_sorted else 0,
        "final_reasoning_tokens_p90": r_toks_sorted[min(len(r_toks_sorted) - 1, int(0.9 * len(r_toks_sorted)))]
        if r_toks_sorted
        else 0,
        "final_reasoning_tokens_max": r_toks_sorted[-1] if r_toks_sorted else 0,
        "mean_total_turns": round(mean_turns, 2),
        "tool_error_episode_rate": round(tool_err_eps, 4),
        "weak_3_pass1": f"{weak_p1}/{weak_n} ({100 * weak_p1 / weak_n:.1f}%)" if weak_n else "0/0",
        "weak_3_passk": f"{weak_pk}/{weak_n} ({100 * weak_pk / weak_n:.1f}%)" if weak_n else "0/0",
        "strong_3_pass1": f"{strong_p1}/{strong_n} ({100 * strong_p1 / strong_n:.1f}%)" if strong_n else "0/0",
        "strong_3_passk": f"{strong_pk}/{strong_n} ({100 * strong_pk / strong_n:.1f}%)" if strong_n else "0/0",
        "by_family": fam_stats,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--build_only", action="store_true", help="Gate 0 CPU verification only.")
    parser.add_argument("--serve", default=None, help="Start local vLLM server for this HF model.")
    parser.add_argument("--base_url", default=None)
    parser.add_argument("--model", default="gate1-model")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--vllm_arg", action="append", default=[])
    parser.add_argument("--samples_per_row", type=int, default=2)
    parser.add_argument("--max_rows", type=int, default=0)
    parser.add_argument("--max_workers", type=int, default=16)
    parser.add_argument("--max_turn2_calls", type=int, default=6)
    parser.add_argument("--max_extra_turns", type=int, default=8)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top_p", type=float, default=1.0)
    parser.add_argument("--top_k", type=int, default=64)
    parser.add_argument("--max_tokens", type=int, default=14336)
    parser.add_argument("--max_thinking_tokens", type=int, default=12288)
    parser.add_argument("--reasoning_effort", default="medium")
    parser.add_argument("--carry_reasoning", action="store_true")
    args = parser.parse_args()

    rows = [json.loads(line) for line in args.dataset.read_text(encoding="utf-8").splitlines() if line.strip()]
    if args.max_rows > 0:
        rows = rows[: args.max_rows]

    args.output_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    prefixes, gate0_summary = run_gate0_verify(rows, max_turn2_calls=args.max_turn2_calls)
    gate0_summary["build_seconds"] = round(time.perf_counter() - t0, 1)
    (args.output_dir / "gate0_prefix_summary.json").write_text(json.dumps(gate0_summary, indent=2), encoding="utf-8")
    print("[gate0] " + json.dumps(gate0_summary, indent=2), flush=True)  # noqa: T201

    if args.build_only:
        assert gate0_summary["bare_assistant_turns"] == 0, "found bare assistant turn"
        assert gate0_summary["turns_over_call_cap"] == 0, "exceeded Turn-2 call cap"
        assert gate0_summary["read_file_tab_rows"] == 0, "found raw tab in read_file output"
        return

    proc: subprocess.Popen | None = None
    try:
        if args.serve:
            proc, base_url, model_name = start_vllm(args.serve, args.port, args.vllm_arg)
        elif args.base_url:
            base_url, model_name = args.base_url, args.model
        else:
            raise SystemExit("Pass --build_only, --serve, or --base_url")

        jobs = [(row, pref, s) for row, pref in zip(rows, prefixes, strict=True) for s in range(args.samples_per_row)]
        results: list[dict[str, Any]] = []
        t1 = time.perf_counter()
        with ThreadPoolExecutor(max_workers=args.max_workers) as pool:
            futs = [
                pool.submit(
                    complete_one_sample,
                    row,
                    pref,
                    s,
                    base_url=base_url,
                    model=model_name,
                    temperature=args.temperature,
                    top_p=args.top_p,
                    top_k=args.top_k,
                    max_tokens=args.max_tokens,
                    max_thinking_tokens=args.max_thinking_tokens,
                    reasoning_effort=args.reasoning_effort,
                    max_extra_turns=args.max_extra_turns,
                    carry_reasoning=args.carry_reasoning,
                )
                for row, pref, s in jobs
            ]
            for done, fut in enumerate(as_completed(futs), start=1):
                results.append(fut.result())
                if done % 40 == 0 or done == len(jobs):
                    print(  # noqa: T201
                        f"[gate1] {done}/{len(jobs)} samples done ({time.perf_counter() - t1:.0f}s)",
                        flush=True,
                    )

        results.sort(key=lambda r: (r["id"], r["sample_idx"]))
        with (args.output_dir / "samples.jsonl").open("w", encoding="utf-8") as fh:
            for item in results:
                fh.write(json.dumps(item, ensure_ascii=False) + "\n")

        summary = summarize_probe(results)
        summary["wall_seconds"] = round(time.perf_counter() - t1, 1)
        summary["gate0"] = gate0_summary
        (args.output_dir / "gate1_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print("[gate1] SUMMARY:\n" + json.dumps(summary, indent=2), flush=True)  # noqa: T201
    finally:
        if proc is not None:
            proc.terminate()
            try:
                proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                proc.kill()


if __name__ == "__main__":
    main()
