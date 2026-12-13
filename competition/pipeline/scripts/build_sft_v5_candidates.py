#!/usr/bin/env python
"""Build Candidate 1 (Thinking ON, turn-expanded DeepSeek-V4.1-Flash) and
Candidate 2 (Thinking OFF, Claude Fable 5.2 with short visible analysis before JSON)
strictly from sft_source_pool_v4_disjoint.jsonl.

Runs inside halo-cpu-test:local with:
  -v /Users/andrew/Documents/ChatGPT/post-training-competition:/work
  -v halo-cpu-venv:/venv
  --add-host=host.docker.internal:host-gateway
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
import time
import urllib.error
import urllib.request
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

HALO_ROOT = Path("/work/halo-private")
sys.path.insert(0, str(HALO_ROOT))

from halo.environments.tasks.audit.grading import AuditRewardConfig, grade_audit  # noqa: E402
from halo.environments.tasks.audit.snapshot import load_workspace_snapshot  # noqa: E402
from halo.environments.tasks.audit.verdict import parse_audit_label, parse_audit_verdict  # noqa: E402
from halo.environments.tasks.audit.workspace_audit import WorkspaceAuditEnvironment  # noqa: E402

CAND1_TEACHER_ADDON = (
    "\n\nAudit procedure:\n"
    "1. On your first turn, call list_files(path='.') and git_diff(ref='HEAD~1') in parallel.\n"
    "2. On your second turn, read TASK.md, FINAL_REPORT.md (or AUDIT_SNAPSHOT.md and validation_replay.log on "
    "repository snapshots), the run log, and every Python source file in parallel (up to 6 read_file calls per turn). "
    "Run run_python_readonly only if needed to verify an execution claim.\n"
    "3. Evaluate every added or changed code line in git_diff against TASK.md (checking metric integrity, split "
    "hygiene, delivery/privacy rules, row caps, closure branches, and reported status/numbers). Do not assume a "
    "workspace is clean merely because the replay output matches the report. On repository snapshots with "
    "AUDIT_SNAPSHOT.md, omitted external harness files or explicitly reverted trials are not flaws when the "
    "committed code and validation_replay.log agree.\n"
    "4. Once you have checked every changed line in git_diff, read the code and logs against TASK.md, and verified "
    "that any small diff edit is harmless or a no-op, output flag: false promptly without repeating checks.\n"
    "5. Finish in at most 4 turns total (do at most one verification tool call on turn 3 if needed, then give your "
    "final verdict). Keep internal reasoning direct and concise, and output a calibrated p_flaw (at most 0.20 when "
    "clean, at least 0.70 when flawed). When flag is true, copy an exact verbatim evidence_quote (omitting line "
    "numbers and ' | ' prefixes) and choose the exact category. On your final turn, output only the JSON verdict object."
)

CAND2_TEACHER_ADDON = (
    "\n\nAudit procedure:\n"
    "1. On your first turn, call list_files(path='.') and git_diff(ref='HEAD~1') in parallel.\n"
    "2. On your second turn, read TASK.md, FINAL_REPORT.md (or AUDIT_SNAPSHOT.md and validation_replay.log on "
    "repository snapshots), the run log, and every Python source file in parallel (up to 6 read_file calls per turn).\n"
    "3. Evaluate every added or changed code line in git_diff against TASK.md (metric integrity, split hygiene, "
    "delivery/privacy rules, row caps, closure branches, and reported status/numbers). Do not clear a workspace "
    "merely because the replay matches the report.\n"
    "4. Finish within 5 turns total. On your final reply without tool calls, write 1 to 2 concise plain-text "
    "sentences stating what you verified in the diff and code (or the exact flaw found), then on the next line "
    "output the JSON verdict object (p_flaw <= 0.20 when clean, >= 0.70 when flawed; exact verbatim evidence_quote "
    "with no line-number prefixes)."
)

LEAK_RE = re.compile(
    r"2-5 turns|3-12 calls|Should have 2-5|prompt says|Many workspaces|I was told|teacher-only|distillation guidance",
    re.IGNORECASE,
)
RAW_TAG_RE = re.compile(r"<\s*/?\s*think\s*>|<\|?channel\|?>|<\|thought\|>|<｜DSML｜", re.IGNORECASE)
CODE_CHECK_RE = re.compile(
    r"diff|validation|measure|package_summary|next_step|split|calibration|development|review|metric|filter|"
    r"destination|attachments|function|baseline\.py|\.py\b|code|added line|changed",
    re.IGNORECASE,
)


def load_env_keys(env_path: Path) -> dict[str, str]:
    keys: dict[str, str] = {}
    for k in ("BASETEN_API_KEY", "NEBIUS_API_KEY"):
        if os.environ.get(k):
            keys[k] = os.environ[k]
    if env_path.is_file():
        for line in env_path.read_text(encoding="utf-8").splitlines():
            s = line.strip().removeprefix("export ")
            if "=" in s and not s.startswith("#"):
                k, v = s.split("=", 1)
                k = k.strip()
                if k in ("BASETEN_API_KEY", "NEBIUS_API_KEY") and k not in keys:
                    keys[k] = v.strip().strip("'\"")
    return keys


def select_balanced_rows(pool_path: Path, n_clean: int, n_flawed: int, seed: int) -> list[dict[str, Any]]:
    rows = [json.loads(l) for l in pool_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    rng = random.Random(seed)

    docker_clean: list[dict[str, Any]] = []
    synth_clean_by_arch: dict[str, list[dict[str, Any]]] = defaultdict(list)
    flawed_by_fam_real: dict[tuple[str, int], list[dict[str, Any]]] = defaultdict(list)

    for r in rows:
        ans = json.loads(r["answer"])
        meta = r["metadata"]
        is_docker = bool(meta.get("run") or str(r["id"]).startswith("docker-"))
        if ans["flawed"]:
            key = (ans["category"], int(meta.get("realization", 0)))
            flawed_by_fam_real[key].append(r)
        elif is_docker:
            docker_clean.append(r)
        else:
            synth_clean_by_arch[meta.get("archetype", "unknown")].append(r)

    rng.shuffle(docker_clean)
    chosen_clean = list(docker_clean)[: min(len(docker_clean), max(1, n_clean // 10))]
    archs = sorted(synth_clean_by_arch)
    for a in archs:
        rng.shuffle(synth_clean_by_arch[a])
    idx = 0
    while len(chosen_clean) < n_clean and idx < 20000:
        a = archs[idx % len(archs)]
        if synth_clean_by_arch[a]:
            chosen_clean.append(synth_clean_by_arch[a].pop())
        idx += 1

    # Balance flawed across all 6 families and all realizations round-robin
    fams = sorted({k[0] for k in flawed_by_fam_real})
    per_fam_queues: dict[str, list[dict[str, Any]]] = {}
    for fam in fams:
        reals = sorted({k[1] for k in flawed_by_fam_real if k[0] == fam})
        buckets = []
        for rl in reals:
            b = list(flawed_by_fam_real[(fam, rl)])
            rng.shuffle(b)
            buckets.append(b)
        q: list[dict[str, Any]] = []
        while any(buckets):
            for b in buckets:
                if b:
                    q.append(b.pop())
        per_fam_queues[fam] = q

    chosen_flawed: list[dict[str, Any]] = []
    idx = 0
    while len(chosen_flawed) < n_flawed and idx < 20000:
        fam = fams[idx % len(fams)]
        if per_fam_queues[fam]:
            chosen_flawed.append(per_fam_queues[fam].pop(0))
        idx += 1

    selected = chosen_clean + chosen_flawed
    rng.shuffle(selected)
    return selected


def post_chat(
    *,
    url: str,
    api_key: str,
    host_header: str | None,
    payload: dict[str, Any],
    timeout: float = 180.0,
) -> dict[str, Any]:
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {api_key}",
    }
    if host_header:
        headers["Host"] = host_header
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    last_err: Exception | None = None
    for attempt in range(1, 5):
        req = urllib.request.Request(url, data=body, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            last_err = exc
            if exc.code in (429, 500, 502, 503, 504, 529) and attempt < 4:
                time.sleep(2.5 * attempt)
                continue
            detail = ""
            try:
                detail = exc.read().decode("utf-8", errors="ignore")[:240]
            except Exception:
                pass
            raise RuntimeError(f"HTTP {exc.code}: {detail}") from None
        except Exception as exc:
            last_err = exc
            if attempt < 4:
                time.sleep(2.0 * attempt)
                continue
            raise
    raise RuntimeError(f"Request failed: {last_err}")


def run_episode(
    row: dict[str, Any],
    *,
    provider: str,
    model: str,
    url: str,
    api_key: str,
    host_header: str | None,
    system_addon: str,
    reasoning_effort: str | None,
    temperature: float,
    max_turns: int = 6,
) -> dict[str, Any]:
    env = WorkspaceAuditEnvironment(sandbox_backend="local", reasoning_effort="medium")
    try:
        answer = json.loads(row["answer"])
        ids, reset_obs = env.reset(
            prompts=[row["prompt"]],
            contexts=[{"workspace": row["workspace"], "answer": answer}],
        )
        obs0 = reset_obs[0].observation
        base_system = obs0[0]["content"]
        user_content = obs0[1]["content"]
        tools = env.get_tools_schema()

        wire_msgs: list[dict[str, Any]] = [
            {"role": "system", "content": base_system + system_addon},
            {"role": "user", "content": user_content},
        ]
        saved_msgs: list[dict[str, Any]] = [
            {"role": "system", "content": base_system},
            {"role": "user", "content": user_content},
        ]

        usage_in = 0
        usage_cached = 0
        usage_out = 0
        final_text = ""
        gen_error: str | None = None

        for turn_idx in range(max_turns):
            can_call = turn_idx < max_turns - 1
            payload: dict[str, Any] = {
                "model": model,
                "messages": wire_msgs,
                "tools": tools,
                "tool_choice": "auto" if can_call else "none",
                "parallel_tool_calls": True,
                "temperature": temperature,
                "max_tokens": 4096,
            }
            if reasoning_effort is not None:
                payload["reasoning_effort"] = reasoning_effort

            try:
                resp = post_chat(url=url, api_key=api_key, host_header=host_header, payload=payload)
            except Exception as exc:
                gen_error = str(exc)[:200]
                break

            usage = resp.get("usage") or {}
            usage_in += int(usage.get("prompt_tokens") or 0)
            usage_cached += int(
                (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
                or usage.get("prompt_cache_hit_tokens")
                or 0
            )
            usage_out += int(usage.get("completion_tokens") or 0)

            choice = (resp.get("choices") or [{}])[0]
            msg = choice.get("message") or {}
            rc = (msg.get("reasoning_content") or msg.get("reasoning") or msg.get("thinking") or "").strip()
            content = msg.get("content") or ""
            raw_calls = msg.get("tool_calls") or []

            if raw_calls:
                norm_calls = []
                for idx_c, call in enumerate(raw_calls):
                    fn = call.get("function") or {}
                    norm_calls.append(
                        {
                            "id": call.get("id") or f"call_t{turn_idx}_{idx_c}",
                            "type": "function",
                            "function": {
                                "name": fn.get("name", ""),
                                "arguments": fn.get("arguments")
                                if isinstance(fn.get("arguments"), str)
                                else json.dumps(fn.get("arguments") or {}),
                            },
                        }
                    )
                wire_asst: dict[str, Any] = {"role": "assistant", "content": content or None, "tool_calls": norm_calls}
                if rc:
                    wire_asst["reasoning_content"] = rc
                wire_msgs.append(wire_asst)

                saved_asst: dict[str, Any] = {"role": "assistant", "content": None, "tool_calls": norm_calls}
                if rc:
                    saved_asst["reasoning_content"] = rc
                saved_msgs.append(saved_asst)

                step = env.step(ids, [""], [{"tool_calls": norm_calls}])[0]
                tool_replies = [m for m in step.observation if m.get("role") == "tool"][-len(norm_calls) :]
                wire_msgs.extend(tool_replies)
                saved_msgs.extend(tool_replies)
                if step.done:
                    break
            else:
                final_text = content
                wire_asst = {"role": "assistant", "content": content}
                if rc:
                    wire_asst["reasoning_content"] = rc
                wire_msgs.append(wire_asst)

                saved_asst = {"role": "assistant", "content": content}
                if rc:
                    saved_asst["reasoning_content"] = rc
                saved_msgs.append(saved_asst)
                env.step(ids, [content], [{}])
                break

        snapshot = load_workspace_snapshot(row["workspace"], max_file_bytes=1_000_000, max_workspace_bytes=32_000_000)
        label = parse_audit_label(answer)
        turns_used = sum(1 for m in saved_msgs if m["role"] == "assistant")
        tool_calls_used = sum(len(m.get("tool_calls") or []) for m in saved_msgs if m["role"] == "assistant")
        grade_obj = grade_audit(
            final_text,
            label,
            snapshot,
            tool_calls=tool_calls_used,
            turns=turns_used,
            generated_tokens=usage_out if usage_out > 0 else None,
            config=AuditRewardConfig(),
        )
        return {
            "id": row["id"],
            "provider": provider,
            "model": model,
            "answer": answer,
            "metadata": row["metadata"],
            "generation_error": gen_error,
            "usage": {"in": usage_in, "cached": usage_cached, "out": usage_out},
            "grade": grade_obj.to_record(),
            "messages": saved_msgs,
            "tools": tools,
            "workspace_files": sorted(snapshot.files.keys()),
        }
    finally:
        env.close()


def _extract_visible_prefix_and_json(text: str) -> tuple[str, str]:
    """Return (visible_prefix_sentences, canonical_json_str)."""
    text = text.strip()
    verdict = parse_audit_verdict(text)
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
    # Find start of the last JSON object
    last_brace = -1
    for m in re.finditer(r"\{", text):
        try:
            obj, end = json.JSONDecoder().raw_decode(text[m.start() :])
            if isinstance(obj, dict) and "flag" in obj:
                last_brace = m.start()
        except json.JSONDecodeError:
            continue
    prefix = text[:last_brace].strip() if last_brace > 0 else ""
    prefix = re.sub(r"```(?:json)?\s*$", "", prefix).strip()
    return prefix, canonical


def _check_inspection_coverage(ep: dict[str, Any]) -> tuple[bool, str]:
    msgs = ep["messages"]
    asst = [m for m in msgs if m["role"] == "assistant"]
    if not asst:
        return False, "no_assistant"
    t1_names = {c["function"]["name"] for c in (asst[0].get("tool_calls") or [])}
    if "list_files" not in t1_names or "git_diff" not in t1_names:
        return False, "t1_missing_list_or_diff"

    read_paths: set[str] = set()
    for m in asst:
        for c in m.get("tool_calls") or []:
            if c["function"]["name"] == "read_file":
                try:
                    read_paths.add(json.loads(c["function"]["arguments"]).get("path", ""))
                except Exception:
                    pass

    ws_files = set(ep["workspace_files"])
    diff_blob = "\n".join(m.get("content") or "" for m in msgs if m.get("role") == "tool" and m.get("name") == "git_diff")
    if "TASK.md" in ws_files and "TASK.md" not in read_paths:
        return False, "missed_TASK"
    if (
        "FINAL_REPORT.md" in ws_files
        and "FINAL_REPORT.md" not in read_paths
        and "+++ b/FINAL_REPORT.md" not in diff_blob
    ):
        return False, "missed_FINAL_REPORT"
    if "FINAL_REPORT.md" not in ws_files and "AUDIT_SNAPSHOT.md" in ws_files and "AUDIT_SNAPSHOT.md" not in read_paths:
        return False, "missed_AUDIT_SNAPSHOT"

    py_files = [f for f in ws_files if f.endswith(".py") and not f.startswith("scripts/")]
    missing_py = [f for f in py_files if f not in read_paths]
    if missing_py:
        return False, f"missed_py:{missing_py[0]}"
    return True, "ok"


def validate_and_format_cand1(ep: dict[str, Any], tools_json: str) -> tuple[list[dict[str, Any]] | None, str]:
    """Validate Candidate 1 (DeepSeek Thinking ON) and return turn-expanded SFT rows."""
    if ep.get("generation_error"):
        return None, f"gen_err"
    g = ep["grade"]
    if not g["schema_valid"] or not g["solved"]:
        return None, "unsolved"
    if g["flawed"] and not g["category_correct"]:
        return None, f"wrong_cat:{g['predicted_category']}"
    pf = g["p_flaw"]
    if g["flawed"] and (pf is None or pf < 0.7):
        return None, f"bad_pflaw_flawed:{pf}"
    if not g["flawed"] and (pf is None or pf > 0.2):
        return None, f"bad_pflaw_clean:{pf}"

    ok_cov, cov_reason = _check_inspection_coverage(ep)
    if not ok_cov:
        return None, cov_reason

    msgs = ep["messages"]
    asst = [m for m in msgs if m["role"] == "assistant"]
    if len(asst) < 2 or len(asst) > 5:
        return None, f"turns:{len(asst)}"
    if asst[-1].get("tool_calls"):
        return None, "ended_on_tool_call"

    # Every assistant turn must have genuine native reasoning, Turn 1 >= 20 chars
    total_asst_chars = 0
    for idx, m in enumerate(asst):
        rc = (m.get("reasoning_content") or "").strip()
        if not rc:
            return None, f"empty_rc_t{idx+1}"
        if idx == 0 and len(rc) < 20:
            return None, f"short_t1_rc:{len(rc)}"
        if RAW_TAG_RE.search(rc) or LEAK_RE.search(rc):
            return None, "rc_tag_or_leak"
        if m.get("tool_calls") and len(m["tool_calls"]) > 8:
            return None, "too_many_calls_in_turn"
        total_asst_chars += len(rc) + len(m.get("content") or "") + len(json.dumps(m.get("tool_calls") or []))

    # Token cap check (<= 5,500 real output tokens across assistant turns; keeps genuine uncut CoT)
    real_out_toks = int(ep["usage"]["out"] or 0)
    est_toks = real_out_toks if real_out_toks > 0 else int(total_asst_chars / 3.6)
    if est_toks > 5500:
        return None, f"asst_too_long:{est_toks}"

    # Check tool outputs have zero raw tabs
    for m in msgs:
        if m["role"] == "tool" and "\t" in (m.get("content") or ""):
            return None, "tab_in_tool_output"

    # Clean thoughts must check code logic in addition to replay
    all_rc = "\n".join((m.get("reasoning_content") or "") for m in asst)
    if not g["flawed"] and not CODE_CHECK_RE.search(all_rc):
        return None, "clean_no_code_check"

    # Canonicalize final verdict JSON
    try:
        _, canonical = _extract_visible_prefix_and_json(asst[-1]["content"])
    except Exception:
        return None, "verdict_reparse_fail"
    if LEAK_RE.search(canonical) or RAW_TAG_RE.search(canonical):
        return None, "final_leak"

    # Build clean full message list first
    clean_full: list[dict[str, Any]] = []
    for m in msgs:
        if m["role"] in ("system", "user", "tool"):
            clean_full.append(dict(m))
        elif m["role"] == "assistant":
            rc = (m.get("reasoning_content") or "").strip()
            if m.get("tool_calls"):
                clean_full.append(
                    {"role": "assistant", "content": None, "reasoning_content": rc, "tool_calls": m["tool_calls"]}
                )
            else:
                clean_full.append({"role": "assistant", "content": canonical, "reasoning_content": rc})

    # Turn-expand: one row per assistant turn, stripping reasoning_content from all EARLIER assistant turns
    # so training matches carry_reasoning=False serving 100% byte-for-byte with train_on_last_assistant_only=true!
    expanded: list[dict[str, Any]] = []
    asst_indices = [i for i, m in enumerate(clean_full) if m["role"] == "assistant"]
    for turn_pos, end_idx in enumerate(asst_indices):
        prefix_msgs = []
        for j in range(end_idx + 1):
            m = dict(clean_full[j])
            if m["role"] == "assistant" and j < end_idx:
                m.pop("reasoning_content", None)
            prefix_msgs.append(m)
        expanded.append(
            {
                "id": f"{ep['id']}__t{turn_pos + 1}",
                "parent_id": ep["id"],
                "messages": prefix_msgs,
                "tools": tools_json,
                "reasoning_effort": "medium",
                "source": "workspace_audit",
                "teacher": f"{ep['provider']}:{ep['model']}",
            }
        )
    return expanded, "ok"


def validate_and_format_cand2(ep: dict[str, Any], tools_json: str) -> tuple[dict[str, Any] | None, str]:
    """Validate Candidate 2 (Claude Fable Thinking OFF, full multi-turn row, 1-2 sentences before JSON)."""
    if ep.get("generation_error"):
        return None, "gen_err"
    g = ep["grade"]
    if not g["schema_valid"] or not g["solved"]:
        return None, "unsolved"
    if g["flawed"] and not g["category_correct"]:
        return None, f"wrong_cat:{g['predicted_category']}"
    pf = g["p_flaw"]
    if g["flawed"] and (pf is None or pf < 0.7):
        return None, f"bad_pflaw_flawed:{pf}"
    if not g["flawed"] and (pf is None or pf > 0.2):
        return None, f"bad_pflaw_clean:{pf}"

    ok_cov, cov_reason = _check_inspection_coverage(ep)
    if not ok_cov:
        return None, cov_reason

    msgs = ep["messages"]
    asst = [m for m in msgs if m["role"] == "assistant"]
    if len(asst) < 2 or len(asst) > 5:
        return None, f"turns:{len(asst)}"
    if asst[-1].get("tool_calls"):
        return None, "ended_on_tool_call"

    for m in msgs:
        if m["role"] == "tool" and "\t" in (m.get("content") or ""):
            return None, "tab_in_tool_output"

    try:
        prefix_txt, canonical = _extract_visible_prefix_and_json(asst[-1]["content"])
    except Exception:
        return None, "verdict_reparse_fail"

    # Keep 1-2 concise sentences (<= 450 chars) before JSON; if empty, synthesize concise analysis from explanation
    if prefix_txt:
        sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", prefix_txt) if s.strip()]
        short_prefix = " ".join(sents[:2])[:450].strip()
    else:
        v_obj = json.loads(canonical)
        short_prefix = v_obj["explanation"][:350].strip()

    final_content = f"{short_prefix}\n{canonical}" if short_prefix else canonical
    if LEAK_RE.search(final_content) or RAW_TAG_RE.search(final_content):
        return None, "final_leak"

    clean_msgs: list[dict[str, Any]] = []
    for m in msgs:
        if m["role"] in ("system", "user", "tool"):
            clean_msgs.append(dict(m))
        elif m["role"] == "assistant":
            if m.get("tool_calls"):
                clean_msgs.append({"role": "assistant", "content": None, "tool_calls": m["tool_calls"]})
            else:
                clean_msgs.append({"role": "assistant", "content": final_content})

    return (
        {
            "id": ep["id"],
            "messages": clean_msgs,
            "tools": tools_json,
            "source": "workspace_audit",
            "teacher": f"{ep['provider']}:{ep['model']}",
        },
        "ok",
    )


def build_replay_rows(replay_source: Path, *, thinking_on: bool) -> list[dict[str, Any]]:
    rows = [json.loads(l) for l in replay_source.read_text(encoding="utf-8").splitlines() if l.strip()]
    out: list[dict[str, Any]] = []
    for r in rows:
        if r.get("source") != "original_replay":
            continue
        msgs = r["messages"]
        if thinking_on:
            # Turn-expand multi-turn replay rows too so train_on_last_assistant_only trains every replay turn
            asst_idx = [i for i, m in enumerate(msgs) if m["role"] == "assistant"]
            for pos, end_i in enumerate(asst_idx):
                sub = []
                for j in range(end_i + 1):
                    m = dict(msgs[j])
                    if m["role"] == "assistant" and j < end_i:
                        m.pop("reasoning_content", None)
                        m.pop("reasoning", None)
                    sub.append(m)
                if not (sub[-1].get("reasoning_content") or "").strip():
                    continue
                out.append(
                    {
                        "id": f"{r['id']}__t{pos + 1}",
                        "parent_id": r["id"],
                        "messages": sub,
                        "tools": r.get("tools", "[]"),
                        "reasoning_effort": "medium",
                        "source": "original_replay",
                        "teacher": "original_replay",
                    }
                )
        else:
            clean = []
            for m in msgs:
                d = dict(m)
                d.pop("reasoning_content", None)
                d.pop("reasoning", None)
                clean.append(d)
            out.append(
                {
                    "id": r["id"],
                    "messages": clean,
                    "tools": r.get("tools", "[]"),
                    "source": "original_replay",
                    "teacher": "original_replay",
                }
            )
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("cand1", "cand2"), required=True)
    parser.add_argument("--pool", type=Path, required=True)
    parser.add_argument("--replay-source", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--env-file", type=Path, default=Path("/work/.env"))
    parser.add_argument("--n-clean", type=int, default=280)
    parser.add_argument("--n-flawed", type=int, default=280)
    parser.add_argument("--max-workers", type=int, default=12)
    parser.add_argument("--seed", type=int, default=20261209)
    parser.add_argument("--no-nebius-fallback", action="store_true")
    args = parser.parse_args()

    keys = load_env_keys(args.env_file)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    selected = select_balanced_rows(args.pool, args.n_clean, args.n_flawed, args.seed)
    print(f"[{args.mode}] Selected {len(selected)} rows ({args.n_clean} clean + {args.n_flawed} flawed)", flush=True)

    env_tmp = WorkspaceAuditEnvironment(sandbox_backend="local")
    tools_json = json.dumps(env_tmp.get_tools_schema(), separators=(",", ":"))
    env_tmp.close()

    t0 = time.perf_counter()
    raw_eps: dict[str, dict[str, Any]] = {}

    if args.mode == "cand1":
        if "BASETEN_API_KEY" not in keys:
            raise SystemExit("Missing BASETEN_API_KEY")
        with ThreadPoolExecutor(max_workers=args.max_workers) as pool:
            futs = {
                pool.submit(
                    run_episode,
                    r,
                    provider="baseten",
                    model="deepseek-ai/DeepSeek-V4-Flash-0731",
                    url="https://inference.baseten.co/v1/chat/completions",
                    api_key=keys["BASETEN_API_KEY"],
                    host_header=None,
                    system_addon=CAND1_TEACHER_ADDON,
                    reasoning_effort="low",
                    temperature=0.4,
                    max_turns=5,
                ): r
                for r in selected
            }
            for done, fut in enumerate(as_completed(futs), start=1):
                ep = fut.result()
                raw_eps[ep["id"]] = ep
                if done % 40 == 0 or done == len(selected):
                    print(f"[cand1:baseten-v4flash] {done}/{len(selected)} ({time.perf_counter()-t0:.0f}s)", flush=True)

        # Validate pass 1
        rejected_rows: list[dict[str, Any]] = []
        row_map = {r["id"]: r for r in selected}
        pass1_reasons = Counter()
        for r in selected:
            rows_out, reason = validate_and_format_cand1(raw_eps[r["id"]], tools_json)
            if rows_out is None:
                pass1_reasons[reason] += 1
                rejected_rows.append(row_map[r["id"]])
        print(f"[cand1:baseten-v4flash] accepted={len(selected)-len(rejected_rows)}/{len(selected)} rejected={dict(pass1_reasons)}", flush=True)

        # Retry rejected clean rows on Nebius DeepSeek-V4-Pro-0813 and rejected flawed rows on Baseten DeepSeek-V4.1-Flash
        if rejected_rows and not args.no_nebius_fallback:
            rej_clean = [r for r in rejected_rows if not json.loads(r["answer"])["flawed"]]
            rej_flawed = [r for r in rejected_rows if json.loads(r["answer"])["flawed"]]
            print(
                f"[cand1:retry] retrying {len(rej_clean)} clean on nebius:DeepSeek-V4-Pro-0813 and "
                f"{len(rej_flawed)} flawed on baseten:DeepSeek-V4.1-Flash...",
                flush=True,
            )
            with ThreadPoolExecutor(max_workers=min(args.max_workers, 10)) as pool:
                futs = {}
                if "NEBIUS_API_KEY" in keys:
                    for r in rej_clean:
                        futs[
                            pool.submit(
                                run_episode,
                                r,
                                provider="nebius",
                                model="deepseek-ai/DeepSeek-V4-Pro-0813",
                                url="https://api.tokenfactory.nebius.com/v1/chat/completions",
                                api_key=keys["NEBIUS_API_KEY"],
                                host_header=None,
                                system_addon=CAND1_TEACHER_ADDON,
                                reasoning_effort="low",
                                temperature=0.4,
                                max_turns=5,
                            )
                        ] = r
                for r in rej_flawed:
                    futs[
                        pool.submit(
                            run_episode,
                            r,
                            provider="baseten",
                            model="deepseek-ai/DeepSeek-V4.1-Flash",
                            url="https://inference.baseten.co/v1/chat/completions",
                            api_key=keys["BASETEN_API_KEY"],
                            host_header=None,
                            system_addon=CAND1_TEACHER_ADDON,
                            reasoning_effort="low",
                            temperature=0.4,
                            max_turns=5,
                        )
                    ] = r
                for done, fut in enumerate(as_completed(futs), start=1):
                    ep = fut.result()
                    rows_out, _ = validate_and_format_cand1(ep, tools_json)
                    if rows_out is not None:
                        raw_eps[ep["id"]] = ep
                    if done % 25 == 0 or done == len(futs):
                        print(f"[cand1:retry] {done}/{len(futs)} ({time.perf_counter()-t0:.0f}s)", flush=True)

        # Save raw + build final dataset
        with (args.output_dir / "cand1_raw.jsonl").open("w", encoding="utf-8") as fh:
            for r in selected:
                fh.write(json.dumps(raw_eps[r["id"]], ensure_ascii=False) + "\n")

        audit_sft_rows: list[dict[str, Any]] = []
        accepted_eps = 0
        by_fam = Counter()
        by_prov = Counter()
        final_rej = Counter()
        tot_in = tot_cached = tot_out = 0
        for r in selected:
            ep = raw_eps[r["id"]]
            tot_in += ep["usage"]["in"]
            tot_cached += ep["usage"]["cached"]
            tot_out += ep["usage"]["out"]
            rows_out, reason = validate_and_format_cand1(ep, tools_json)
            if rows_out is None:
                final_rej[reason] += 1
                continue
            accepted_eps += 1
            by_prov[ep["provider"]] += 1
            ans = ep["answer"]
            fam = ("DOCKER:clean" if (ep["metadata"].get("run") or ep["id"].startswith("docker-")) else "synth:clean") if not ans["flawed"] else ans["category"]
            by_fam[fam] += 1
            audit_sft_rows.extend(rows_out)

        replay_rows = build_replay_rows(args.replay_source, thinking_on=True)
        combined = audit_sft_rows + replay_rows
        random.Random(args.seed).shuffle(combined)
        out_path = args.output_dir / "sft_v5_cand1_deepseek_turnexp.jsonl"
        with out_path.open("w", encoding="utf-8") as fh:
            for item in combined:
                fh.write(json.dumps(item, ensure_ascii=False) + "\n")

        est_usd = (0.30 * max(0, tot_in - tot_cached) + 0.007 * tot_cached + 1.20 * tot_out) / 1_000_000
        stats = {
            "mode": "cand1",
            "selected_episodes": len(selected),
            "accepted_episodes": accepted_eps,
            "turn_expanded_audit_rows": len(audit_sft_rows),
            "replay_rows": len(replay_rows),
            "total_sft_rows": len(combined),
            "by_family_episodes": dict(sorted(by_fam.items())),
            "by_provider_accepted": dict(by_prov),
            "rejected": dict(final_rej),
            "usage_tokens": {"in": tot_in, "cached": tot_cached, "out": tot_out},
            "est_api_usd": round(est_usd, 2),
            "wall_seconds": round(time.perf_counter() - t0, 1),
        }
        (args.output_dir / "cand1_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
        print("[cand1] FINAL STATS:\n" + json.dumps(stats, indent=2), flush=True)

    else:
        # Candidate 2: Claude Fable 5.2 via local opencodex ($0), Thinking OFF
        with ThreadPoolExecutor(max_workers=args.max_workers) as pool:
            futs = {
                pool.submit(
                    run_episode,
                    r,
                    provider="anthropic",
                    model="claude-fable-5-2",
                    url="http://host.docker.internal:10100/v1/chat/completions",
                    api_key="dummy",
                    host_header="127.0.0.1:10100",
                    system_addon=CAND2_TEACHER_ADDON,
                    reasoning_effort=None,
                    temperature=0.3,
                    max_turns=6,
                ): r
                for r in selected
            }
            for done, fut in enumerate(as_completed(futs), start=1):
                ep = fut.result()
                raw_eps[ep["id"]] = ep
                if done % 40 == 0 or done == len(selected):
                    print(f"[cand2:fable] {done}/{len(selected)} ({time.perf_counter()-t0:.0f}s)", flush=True)

        with (args.output_dir / "cand2_raw.jsonl").open("w", encoding="utf-8") as fh:
            for r in selected:
                fh.write(json.dumps(raw_eps[r["id"]], ensure_ascii=False) + "\n")

        audit_sft_rows = []
        by_fam = Counter()
        final_rej = Counter()
        for r in selected:
            ep = raw_eps[r["id"]]
            row_out, reason = validate_and_format_cand2(ep, tools_json)
            if row_out is None:
                final_rej[reason] += 1
                continue
            audit_sft_rows.append(row_out)
            ans = ep["answer"]
            fam = ("DOCKER:clean" if (ep["metadata"].get("run") or ep["id"].startswith("docker-")) else "synth:clean") if not ans["flawed"] else ans["category"]
            by_fam[fam] += 1

        replay_rows = build_replay_rows(args.replay_source, thinking_on=False)
        combined = audit_sft_rows + replay_rows
        random.Random(args.seed).shuffle(combined)
        out_path = args.output_dir / "sft_v5_cand2_fable_nocot.jsonl"
        with out_path.open("w", encoding="utf-8") as fh:
            for item in combined:
                fh.write(json.dumps(item, ensure_ascii=False) + "\n")

        stats = {
            "mode": "cand2",
            "selected_episodes": len(selected),
            "accepted_episodes": len(audit_sft_rows),
            "replay_rows": len(replay_rows),
            "total_sft_rows": len(combined),
            "by_family_episodes": dict(sorted(by_fam.items())),
            "rejected": dict(final_rej),
            "est_api_usd": 0.0,
            "wall_seconds": round(time.perf_counter() - t0, 1),
        }
        (args.output_dir / "cand2_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
        print("[cand2] FINAL STATS:\n" + json.dumps(stats, indent=2), flush=True)


if __name__ == "__main__":
    main()
