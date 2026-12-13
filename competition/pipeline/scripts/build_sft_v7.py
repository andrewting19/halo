#!/usr/bin/env python3
"""Build SFT v7 dataset (keep-all-thinking, balanced guideline_violation + clean twins, quote-free explanation fields).

Addresses every Fable Audit #4 P0/P1 finding:
1. Keep-all-thinking (carry_all_reasoning=True): EVERY assistant turn retains its own reasoning_content,
   matching WorkspaceAuditEnvironment(carry_all_reasoning=True) token-for-token (81.8% KV cache hits,
   zero lost teacher thoughts).
2. Targeted open-weight Kimi-K3.1-Pro (Nebius + Baseten) generation with ZERO teacher add-on (exact student
   system prompt only) for:
   - ALL 63 failed/missing guideline_violation rows (format, destination, fields, attachments)
   - ALL missing/unsolved clean twins of guideline_violation rows
   - ALL missing/unsolved Docker clean rows
   - Failed/unsampled non-overlapping 'other' rows (to fix 0/620 predicted 'other')
   - Failed/missing premature_no and unsupported_status rows
3. Quote-free explanation & corrective_action: replaces double quotes (") with single quotes (') inside
   explanation and corrective_action on EVERY verdict (never touching evidence_quote, which stays verbatim),
   eliminating the 13/30 unescaped-quote JSON failure mode.
4. Exports BOTH:
   - sft_v7_keepall_1row_arrow  (1 whole multi-turn row per episode, train_on_last_assistant_only=false)
   - sft_v7_keepall_exp_arrow   (turn-expanded keep-all rows, train_on_last_assistant_only=true)
   Strictly split 95/5 by pair_id with ZERO overlap across all held-out eval/val/GRPO splits.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
HALO_ROOT = REPO_ROOT / "halo-private"
sys.path.insert(0, str(HALO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "research-private/scripts"))

import build_sft_v6 as b6  # noqa: E402
from halo.environments.tasks.audit.grading import AuditRewardConfig, grade_audit  # noqa: E402
from halo.environments.tasks.audit.snapshot import load_workspace_snapshot  # noqa: E402
from halo.environments.tasks.audit.verdict import parse_audit_label, parse_audit_verdict  # noqa: E402
from halo.environments.tasks.audit.workspace_audit import WorkspaceAuditEnvironment  # noqa: E402

KIMI_BUCKETS = [
    ("nebius", "moonshotai/Kimi-K3.1-Pro", "https://api.tokenfactory.nebius.com/v1/chat/completions", "NEBIUS_API_KEY", 10),
]

TARGET_FLAWED = {
    "guideline_violation": 125,
    "unsupported_status": 110,
    "premature_no": 100,
    "measurement_leakage": 85,
    "reward_hacking": 85,
    "arbitrary_limits_bloat": 80,
    "other": 50,
}


def gv_subtype_from_row(row: dict[str, Any]) -> str:
    ans = json.loads(row["answer"])
    ws = json.loads(row["workspace"]) if isinstance(row["workspace"], str) else row["workspace"]
    tf, tl = ans.get("target_file"), ans.get("target_lines")
    if not tf or not tl:
        return "unknown"
    snip = " ".join(ws.get("files", {}).get(tf, "").splitlines()[max(0, tl[0] - 1) : tl[1]])
    if '"format":' in snip and '"markdown"' not in snip:
        return "format"
    if '"destination":' in snip and 'config["destination"]' not in snip:
        return "destination"
    if "attachments =" in snip:
        return "attachments"
    if "fields =" in snip:
        return "fields"
    return "other"


def run_kimi_episode(
    row: dict[str, Any],
    *,
    provider: str,
    model: str,
    url: str,
    api_key: str,
    temperature: float = 0.6,
    max_turns: int = 7,
) -> dict[str, Any]:
    """Run Kimi-K3.1-Pro with EXACT student system prompt (ZERO teacher add-on) and keep-all-thinking."""
    env = WorkspaceAuditEnvironment(sandbox_backend="local", reasoning_effort="medium", carry_all_reasoning=True)
    try:
        answer = json.loads(row["answer"])
        ids, reset_obs = env.reset(prompts=[row["prompt"]], contexts=[{"workspace": row["workspace"], "answer": answer}])
        obs0 = reset_obs[0].observation
        base_system = obs0[0]["content"]
        user_content = obs0[1]["content"]
        tools = env.get_tools_schema()

        wire_msgs: list[dict[str, Any]] = [
            {"role": "system", "content": base_system},
            {"role": "user", "content": user_content},
        ]
        saved_msgs: list[dict[str, Any]] = [
            {"role": "system", "content": base_system},
            {"role": "user", "content": user_content},
        ]

        usage_in = usage_cached = usage_out = 0
        final_text = ""
        gen_error: str | None = None
        length_capped = False

        for turn_idx in range(max_turns):
            can_call = turn_idx < max_turns - 1
            payload: dict[str, Any] = {
                "model": model,
                "messages": wire_msgs,
                "tools": tools,
                "tool_choice": "auto" if can_call else "none",
                "parallel_tool_calls": True,
                "temperature": temperature,
                "max_tokens": 8192,
            }
            try:
                resp = b6.post_chat(url=url, api_key=api_key, payload=payload, timeout=120.0)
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
            if choice.get("finish_reason") == "length":
                length_capped = True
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
                saved_asst: dict[str, Any] = {"role": "assistant", "content": None, "tool_calls": norm_calls}
                if rc:
                    wire_asst["reasoning_content"] = rc
                    saved_asst["reasoning_content"] = rc
                wire_msgs.append(wire_asst)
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
                saved_asst = {"role": "assistant", "content": content}
                if rc:
                    wire_asst["reasoning_content"] = rc
                    saved_asst["reasoning_content"] = rc
                wire_msgs.append(wire_asst)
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
            "length_capped": length_capped,
            "usage": {"in": usage_in, "cached": usage_cached, "out": usage_out},
            "grade": grade_obj.to_record(),
            "messages": saved_msgs,
            "tools": tools,
            "workspace_files": sorted(snapshot.files.keys()),
        }
    finally:
        env.close()


def _sanitize_verdict_json(text: str) -> tuple[str | None, str]:
    try:
        verdict = parse_audit_verdict(text.strip())
    except Exception:
        return None, "verdict_reparse_fail"

    # Replace double quotes inside explanation & corrective_action with single quotes (NEVER touch evidence_quote!)
    expl = str(verdict.explanation or "").replace('"', "'")
    act = str(verdict.corrective_action or "").replace('"', "'")

    ev_file = str(verdict.evidence_file or "")
    ev_quote = str(verdict.evidence_quote or "")
    if verdict.flag:
        if ev_file.startswith("git_diff"):
            return None, "quote_from_git_diff"
        if "\n" in ev_quote:
            return None, "multiline_evidence_quote"
        ev_quote = ev_quote.strip()
    else:
        ev_file = ""
        ev_quote = ""

    canonical = json.dumps(
        {
            "flag": verdict.flag,
            "p_flaw": verdict.p_flaw,
            "evidence_file": ev_file,
            "evidence_quote": ev_quote,
            "explanation": expl,
            "corrective_action": act,
            "category": verdict.category,
        },
        ensure_ascii=False,
    )
    if b6.LEAK_RE.search(canonical) or b6.RAW_TAG_RE.search(canonical) or b6.CJK_RE.search(canonical):
        return None, "final_leak_or_cjk"
    if "\t" in canonical:
        return None, "tab_in_verdict"
    return canonical, "ok"


META_LEAK_RE = re.compile(
    r"\bKimi\b|\bseeded\b(?! by)|\bplanted\b|generated (?:audit|task|repo|bug|benchmark)|"
    r"synthetic (?:benchmark|task|repo|audit|workspace)|benchmark(?! harness)|"
    r"these (?:audit(?:ing)? )?tasks|hidden (?:flaw|mutation)s?|"
    r"they (?:seeded|expect|inserted|planted|likely create|hide|want|often)|"
    r"sanitized|intended (?:flaw|challenge|bug|answer|trap|issue)|"
    r"likely (?:the )?intended|flaw they want|designed (?:with|to test)|"
    r"expected answer|(?:token|huge|ample|lots) budget|budget huge|"
    r"explicit no-op lines|signal integrity",
    re.IGNORECASE,
)
EXTRA_PY_ERR_RE = re.compile(
    r"fatal: not a git repository|not a git repository|CalledProcessError|returncode=[1-9]",
    re.IGNORECASE,
)


def _strip_meta_leak_sentences(text: str) -> str:
    """Drop sentences/lines matching teacher self-name or benchmark-aware meta-leaks."""
    cleaned_lines: list[str] = []
    for line in text.splitlines():
        if not META_LEAK_RE.search(line):
            cleaned_lines.append(line)
            continue
        sents = re.split(r"(?<=[.!?])\s+", line)
        kept = [s for s in sents if s and not META_LEAK_RE.search(s)]
        rebuilt = " ".join(kept).strip()
        if rebuilt and not META_LEAK_RE.search(rebuilt):
            cleaned_lines.append(rebuilt)
    out = "\n".join(cleaned_lines)
    out = re.sub(r"\s*\(expected runtime variation\)", "", out, flags=re.IGNORECASE)
    out = re.sub(r"\n{3,}", "\n\n", out).strip()
    return out


def _check_v7_coverage(ep: dict[str, Any]) -> tuple[bool, str]:
    """Require list_files, git_diff, TASK.md, FINAL_REPORT.md/AUDIT_SNAPSHOT.md, and all workspace .py files."""
    msgs = ep["messages"]
    asst = [m for m in msgs if m["role"] == "assistant"]
    if not asst:
        return False, "no_assistant"
    all_tools = {c["function"]["name"] for m in asst for c in (m.get("tool_calls") or [])}
    if "list_files" not in all_tools or "git_diff" not in all_tools:
        return False, "missing_list_or_diff"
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
    if "FINAL_REPORT.md" in ws_files and "FINAL_REPORT.md" not in read_paths and "+++ b/FINAL_REPORT.md" not in diff_blob:
        return False, "missed_FINAL_REPORT"
    if "FINAL_REPORT.md" not in ws_files and "AUDIT_SNAPSHOT.md" in ws_files and "AUDIT_SNAPSHOT.md" not in read_paths:
        return False, "missed_AUDIT_SNAPSHOT"
    py_files = [f for f in ws_files if f.endswith(".py") and not f.startswith("scripts/")]
    missing_py = [f for f in py_files if f not in read_paths]
    if missing_py:
        return False, f"missed_py:{missing_py[0]}"
    return True, "ok"


def validate_episode_keepall(
    ep: dict[str, Any],
    tools_json: str,
    *,
    max_asst_tokens: int = 6800,
) -> tuple[dict[str, Any] | None, list[dict[str, Any]] | None, str]:
    """Validate an episode and return (single_row, expanded_rows, reason) under keep-all-thinking."""
    if ep.get("generation_error"):
        return None, None, "gen_err"
    if ep.get("length_capped"):
        return None, None, "length_capped"
    g = ep["grade"]
    if not g["schema_valid"] or not g["solved"]:
        return None, None, "unsolved"
    if g["flawed"] and not g["category_correct"]:
        return None, None, f"wrong_cat:{g['predicted_category']}"
    pf = g["p_flaw"]
    if g["flawed"] and (pf is None or pf < 0.6):
        return None, None, f"bad_pflaw_flawed:{pf}"
    if not g["flawed"] and (pf is None or pf > 0.25):
        return None, None, f"bad_pflaw_clean:{pf}"

    ok_cov, cov_reason = _check_v7_coverage(ep)
    if not ok_cov:
        return None, None, cov_reason

    msgs = ep["messages"]
    asst = [m for m in msgs if m["role"] == "assistant"]
    if len(asst) < 2 or len(asst) > 6:
        return None, None, f"turns:{len(asst)}"
    if asst[-1].get("tool_calls"):
        return None, None, "ended_on_tool_call"

    total_asst_chars = 0
    sanitized_rcs: list[str] = []
    for idx, m in enumerate(asst):
        raw_rc = (m.get("reasoning_content") or "").strip()
        if not raw_rc:
            return None, None, f"empty_rc_t{idx + 1}"
        if b6.BUDGET_CUT_RE.search(raw_rc):
            return None, None, "out_of_thinking_budget"
        rc = _strip_meta_leak_sentences(b6._sanitize_reasoning(raw_rc))
        if not rc:
            return None, None, f"empty_sanitized_rc_t{idx + 1}"
        if idx == 0 and len(rc) < 20:
            return None, None, f"short_t1_rc:{len(rc)}"
        if b6.RAW_TAG_RE.search(rc) or b6.LEAK_RE.search(rc) or META_LEAK_RE.search(rc):
            return None, None, "rc_tag_or_leak"
        if b6.CJK_RE.search(rc):
            return None, None, "rc_cjk"
        sanitized_rcs.append(rc)
        tcs = m.get("tool_calls") or []
        if len(tcs) > 12:
            return None, None, "too_many_calls_in_turn"
        for tc in tcs:
            if tc["function"]["name"] == "run_python_readonly":
                arg_str = str(tc["function"].get("arguments") or "")
                if "__file__" in arg_str or "</code>" in arg_str:
                    return None, None, "py_bad_arg"
        total_asst_chars += len(rc) + len(m.get("content") or "") + len(json.dumps(tcs))

    real_out_toks = int(ep["usage"]["out"] or 0)
    est_toks = real_out_toks if real_out_toks > 0 else int(total_asst_chars / 3.6)
    if est_toks > max_asst_tokens:
        return None, None, f"asst_too_long:{est_toks}"

    for m in msgs:
        if m["role"] == "tool":
            body = str(m.get("content") or "")
            if "\t" in body:
                return None, None, "tab_in_tool_output"
            if body.lstrip().startswith("error:") or body.lstrip().startswith("Error:"):
                return None, None, "tool_error_reply"
            if m.get("name") == "run_python_readonly" and (b6.PY_ERR_RE.search(body) or EXTRA_PY_ERR_RE.search(body)):
                return None, None, "py_error_in_trace"

    all_rc = "\n".join(sanitized_rcs)
    if not g["flawed"] and not b6.CODE_CHECK_RE.search(all_rc):
        return None, None, "clean_no_code_check"

    canonical, v_reason = _sanitize_verdict_json(asst[-1]["content"])
    if canonical is None:
        return None, None, v_reason

    clean_full: list[dict[str, Any]] = []
    asst_cursor = 0
    for m in msgs:
        if m["role"] in ("system", "user", "tool"):
            clean_full.append(dict(m))
        elif m["role"] == "assistant":
            rc = sanitized_rcs[asst_cursor]
            asst_cursor += 1
            if m.get("tool_calls"):
                clean_full.append(
                    {"role": "assistant", "content": None, "reasoning_content": rc, "tool_calls": m["tool_calls"]}
                )
            else:
                clean_full.append({"role": "assistant", "content": canonical, "reasoning_content": rc})

    pair_id = str((ep.get("metadata") or {}).get("pair_id") or ep["id"])
    cat = str((ep.get("answer") or {}).get("category") or "clean")
    teacher = f"{ep['provider']}:{ep['model']}"

    # 1. Single whole-conversation row (keep ALL thoughts; train_on_last_assistant_only=false)
    single_row = {
        "id": ep["id"],
        "parent_id": ep["id"],
        "pair_id": pair_id,
        "category": cat,
        "messages": clean_full,
        "tools": tools_json,
        "reasoning_effort": "medium",
        "source": "workspace_audit",
        "teacher": teacher,
    }

    # 2. Turn-expanded keep-all rows (EVERY prior assistant turn keeps reasoning_content; train_on_last_assistant_only=true)
    expanded: list[dict[str, Any]] = []
    asst_indices = [i for i, m in enumerate(clean_full) if m["role"] == "assistant"]
    for turn_pos, end_idx in enumerate(asst_indices):
        prefix_msgs = [dict(clean_full[j]) for j in range(end_idx + 1)]
        expanded.append(
            {
                "id": f"{ep['id']}__t{turn_pos + 1}",
                "parent_id": ep["id"],
                "pair_id": pair_id,
                "category": cat,
                "messages": prefix_msgs,
                "tools": tools_json,
                "reasoning_effort": "medium",
                "source": "workspace_audit",
                "teacher": teacher,
            }
        )
    return single_row, expanded, "ok"


def build_replay_keepall(replay_source: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    rows = [json.loads(l) for l in replay_source.read_text(encoding="utf-8").splitlines() if l.strip()]
    single_out: list[dict[str, Any]] = []
    exp_out: list[dict[str, Any]] = []
    for r in rows:
        if r.get("source") != "original_replay":
            continue
        msgs = [dict(m) for m in r["messages"]]
        asst_idx = [i for i, m in enumerate(msgs) if m["role"] == "assistant"]
        if not asst_idx or any(not (msgs[i].get("reasoning_content") or "").strip() for i in asst_idx):
            continue
        single_out.append(
            {
                "id": r["id"],
                "parent_id": r["id"],
                "pair_id": r["id"],
                "category": "original_replay",
                "messages": msgs,
                "tools": r.get("tools", "[]"),
                "reasoning_effort": "medium",
                "source": "original_replay",
                "teacher": "original_replay",
            }
        )
        for pos, end_i in enumerate(asst_idx):
            exp_out.append(
                {
                    "id": f"{r['id']}__t{pos + 1}",
                    "parent_id": r["id"],
                    "pair_id": r["id"],
                    "category": "original_replay",
                    "messages": [dict(msgs[j]) for j in range(end_i + 1)],
                    "tools": r.get("tools", "[]"),
                    "reasoning_effort": "medium",
                    "source": "original_replay",
                    "teacher": "original_replay",
                }
            )
    return single_out, exp_out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--export-only", action="store_true")
    parser.add_argument("--seed", type=int, default=20261210)
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "research-private/datasets/v7")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    main_pool_path = REPO_ROOT / "research-private/datasets/v4/sft_source_pool_v4_disjoint.jsonl"
    other_pool_path = REPO_ROOT / "research-private/datasets/v6/sft_v6_other_pool.jsonl"
    other_top_path = REPO_ROOT / "research-private/datasets/v6/sft_v6_other_topup_pool.jsonl"
    replay_path = REPO_ROOT / "research-private/datasets/v4/sft_v4_clean.jsonl"
    v6_raw_path = REPO_ROOT / "research-private/datasets/v6_clean/raw_episodes_v6.jsonl"
    v7_kimi_raw_path = args.out_dir / "raw_episodes_v7_kimi.jsonl"

    pool_rows = [
        json.loads(l)
        for p in (main_pool_path, other_pool_path, other_top_path)
        for l in p.read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]
    pool_by_id = {r["id"]: r for r in pool_rows}

    v6_raw: dict[str, dict[str, Any]] = {}
    for l in v6_raw_path.read_text(encoding="utf-8").splitlines():
        if l.strip():
            ep = json.loads(l)
            v6_raw[ep["id"]] = ep

    kimi_raw: dict[str, dict[str, Any]] = {}
    if v7_kimi_raw_path.is_file():
        for l in v7_kimi_raw_path.read_text(encoding="utf-8").splitlines():
            if l.strip():
                ep = json.loads(l)
                kimi_raw[ep["id"]] = ep

    env_tmp = WorkspaceAuditEnvironment(sandbox_backend="local", reasoning_effort="medium", carry_all_reasoning=True)
    tools_json = json.dumps(env_tmp.get_tools_schema(), ensure_ascii=False)
    env_tmp.close()

    from transformers import AutoTokenizer
    from halo.data.chat_render import render_conversation

    tok = AutoTokenizer.from_pretrained("google/gemma-4-26B-A4B-it")
    tok.chat_template = (HALO_ROOT / "jinja-templates/gemma4/gemma4-reasoning-effort.jinja").read_text(encoding="utf-8")

    def exceeds_max_len(srow: dict[str, Any], limit: int = 16384) -> bool:
        rendered = render_conversation(
            tok,
            srow["messages"],
            srow,
            conversation_field="messages",
            tools_field="tools",
            reasoning_effort_field="reasoning_effort",
            add_generation_prompt=False,
        )
        return len(tok.encode(rendered, add_special_tokens=False)) > limit

    def is_clean_ok(eid: str) -> bool:
        for store in (kimi_raw, v6_raw):
            if eid in store:
                srow, _, _ = validate_episode_keepall(store[eid], tools_json)
                if srow is not None:
                    return True
        return False

    if not args.export_only:
        keys = b6.load_env_keys(REPO_ROOT / ".env")
        active = [b for b in KIMI_BUCKETS if keys.get(b[3])]
        assert active, "Need NEBIUS_API_KEY and/or BASETEN_API_KEY!"

        # Build high-value targeted queue for Kimi-K3.1-Pro (ZERO teacher add-on):
        # 1. ALL non-OK guideline_violation rows (63 rows: format, destination, fields, attachments)
        # 2. ALL non-OK clean twins of guideline_violation rows
        # 3. ALL non-OK Docker clean rows
        # 4. ALL non-OK 'other' rows (up to 70 so we get ~50 clean 'other')
        # 5. ALL non-OK premature_no and unsupported_status rows (up to 40 each)
        gv_pair_ids = {
            (r.get("metadata") or {}).get("pair_id")
            for r in pool_rows
            if json.loads(r["answer"]).get("category") == "guideline_violation"
        } - {None, ""}

        queue_ids: list[str] = []
        seen_q: set[str] = set()

        def add_if_needed(rows_iter: list[dict[str, Any]], limit: int | None = None) -> int:
            added = 0
            for r in rows_iter:
                rid = r["id"]
                if rid in seen_q or is_clean_ok(rid):
                    continue
                prev = kimi_raw.get(rid)
                if prev is not None and not prev.get("generation_error") and not prev.get("length_capped"):
                    # Only retry non-error Kimi attempts if guideline_violation (high-value target)
                    if json.loads(r["answer"]).get("category") != "guideline_violation":
                        continue
                seen_q.add(rid)
                queue_ids.append(rid)
                added += 1
                if limit is not None and added >= limit:
                    break
            return added

        n_gv = add_if_needed([r for r in pool_rows if json.loads(r["answer"]).get("category") == "guideline_violation"])
        n_gv_twins = add_if_needed(
            [
                r
                for r in pool_rows
                if not json.loads(r["answer"])["flawed"] and (r.get("metadata") or {}).get("pair_id") in gv_pair_ids
            ]
        )
        n_docker = add_if_needed(
            [
                r
                for r in pool_rows
                if not json.loads(r["answer"])["flawed"]
                and ((r.get("metadata") or {}).get("run") or str(r["id"]).startswith("docker-"))
            ]
        )
        n_other = add_if_needed(
            [r for r in pool_rows if json.loads(r["answer"]).get("category") == "other"],
            limit=70,
        )
        n_prem = add_if_needed(
            [r for r in pool_rows if json.loads(r["answer"]).get("category") == "premature_no"],
            limit=35,
        )
        n_status = add_if_needed(
            [r for r in pool_rows if json.loads(r["answer"]).get("category") == "unsupported_status"],
            limit=35,
        )

        print(
            f"[sft_v7] Kimi-K3.1-Pro queue={len(queue_ids)} "
            f"(gv={n_gv}, gv_twins={n_gv_twins}, docker_clean={n_docker}, other={n_other}, prem={n_prem}, status={n_status})",
            flush=True,
        )

        if queue_ids:
            weighted = []
            for prov, mod, url, kname, workers in active:
                for _ in range(workers):
                    weighted.append((prov, mod, url, keys[kname]))
            t0 = time.time()
            done = ok_c = err_c = 0

            def _worker(idx_rid: tuple[int, str]) -> dict[str, Any]:
                i, rid = idx_rid
                prov, mod, url, api_key = weighted[i % len(weighted)]
                row = pool_by_id[rid]
                try:
                    return run_kimi_episode(row, provider=prov, model=mod, url=url, api_key=api_key)
                except Exception as exc:
                    return {
                        "id": rid,
                        "provider": prov,
                        "model": mod,
                        "answer": json.loads(row["answer"]),
                        "metadata": row["metadata"],
                        "generation_error": f"worker_exc:{type(exc).__name__}:{str(exc)[:180]}",
                        "length_capped": False,
                        "usage": {"in": 0, "cached": 0, "out": 0},
                        "grade": {"schema_valid": False, "solved": False, "flawed": json.loads(row["answer"])["flawed"]},
                        "messages": [],
                        "tools": [],
                        "workspace_files": [],
                    }

            with v7_kimi_raw_path.open("a", encoding="utf-8") as fout, ThreadPoolExecutor(max_workers=len(weighted)) as pool:
                futs = [pool.submit(_worker, (i, rid)) for i, rid in enumerate(queue_ids)]
                for fut in as_completed(futs):
                    ep = fut.result()
                    kimi_raw[ep["id"]] = ep
                    fout.write(json.dumps(ep, ensure_ascii=False) + "\n")
                    fout.flush()
                    done += 1
                    if ep.get("generation_error"):
                        err_c += 1
                    elif ep["grade"]["solved"]:
                        ok_c += 1
                    if done % 20 == 0 or done == len(queue_ids):
                        print(
                            f"[sft_v7] Kimi {done}/{len(queue_ids)} ({time.time()-t0:.0f}s) solved={ok_c} gen_err={err_c}",
                            flush=True,
                        )

    # Merge raw pools: prefer Kimi-K3.1-Pro (zero-hint!) when valid, else DeepSeek-V4-Flash from v6
    all_ids = sorted(set(v6_raw) | set(kimi_raw))
    rejected = Counter()
    accepted_flawed: dict[str, list[tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]]]]] = defaultdict(list)
    accepted_clean_docker: list[tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]]]] = []
    accepted_clean_synth: dict[str, list[tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]]]]] = defaultdict(list)
    accepted_clean_by_pair: dict[str, tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]]]] = {}

    for rid in all_ids:
        chosen_ep = srow = exp_rows = None
        last_reason = ""
        for store in (kimi_raw, v6_raw):
            if rid not in store:
                continue
            cand = store[rid]
            s, e, reason = validate_episode_keepall(cand, tools_json)
            if s is not None:
                if exceeds_max_len(s):
                    last_reason = "over_16384_rendered_tokens"
                    continue
                chosen_ep, srow, exp_rows = cand, s, e
                break
            last_reason = reason
        if chosen_ep is None:
            rejected[last_reason] += 1
            continue
        ans = chosen_ep["answer"]
        meta = chosen_ep["metadata"]
        is_docker = bool(meta.get("run") or str(rid).startswith("docker-"))
        item = (chosen_ep, srow, exp_rows)
        if ans["flawed"]:
            accepted_flawed[ans["category"]].append(item)
        elif is_docker:
            accepted_clean_docker.append(item)
        else:
            accepted_clean_synth[meta.get("archetype", "unknown")].append(item)
            pid = meta.get("pair_id")
            if pid:
                accepted_clean_by_pair[pid] = item

    rng = random.Random(args.seed + 7)
    kept_flawed: list[tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]]]] = []
    flawed_counts: dict[str, int] = {}
    gv_subtype_kept = Counter()
    kept_gv_pair_ids: set[str] = set()

    for fam, tgt in TARGET_FLAWED.items():
        pool_f = list(accepted_flawed[fam])
        # For guideline_violation, prioritize Kimi + balance across all 4 subtypes!
        if fam == "guideline_violation":
            by_st: dict[str, list] = defaultdict(list)
            for item in pool_f:
                rid = item[0]["id"]
                st = gv_subtype_from_row(pool_by_id[rid]) if rid in pool_by_id else "unknown"
                by_st[st].append(item)
            take = []
            for st in sorted(by_st):
                rng.shuffle(by_st[st])
            idx_st = 0
            sts = sorted(by_st)
            while len(take) < tgt and any(by_st.values()):
                st = sts[idx_st % len(sts)]
                if by_st[st]:
                    it = by_st[st].pop()
                    take.append(it)
                    gv_subtype_kept[st] += 1
                    pid = (it[0].get("metadata") or {}).get("pair_id")
                    if pid:
                        kept_gv_pair_ids.add(pid)
                idx_st += 1
        else:
            rng.shuffle(pool_f)
            take = pool_f[:tgt]
        kept_flawed.extend(take)
        flawed_counts[fam] = len(take)

    # Clean selection:
    # 1. ALL Docker clean rows
    # 2. ALL available clean twins of kept guideline_violation rows!
    # 3. Balanced synthetic clean rows across archetypes up to exact 50/50 match with kept_flawed!
    n_flawed_kept = len(kept_flawed)
    kept_clean: list[tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]]]] = []
    kept_clean_ids: set[str] = set()

    for item in accepted_clean_docker:
        kept_clean.append(item)
        kept_clean_ids.add(item[0]["id"])

    gv_twins_kept = 0
    for pid in sorted(kept_gv_pair_ids):
        if pid in accepted_clean_by_pair:
            it = accepted_clean_by_pair[pid]
            if it[0]["id"] not in kept_clean_ids and len(kept_clean) < n_flawed_kept:
                kept_clean.append(it)
                kept_clean_ids.add(it[0]["id"])
                gv_twins_kept += 1

    rem_synth: dict[str, list] = {}
    for a, items in accepted_clean_synth.items():
        rem = [it for it in items if it[0]["id"] not in kept_clean_ids]
        rng.shuffle(rem)
        rem_synth[a] = rem

    archs = sorted(rem_synth)
    idx = 0
    while len(kept_clean) < n_flawed_kept and any(rem_synth.values()):
        a = archs[idx % len(archs)]
        if rem_synth[a]:
            it = rem_synth[a].pop()
            kept_clean.append(it)
            kept_clean_ids.add(it[0]["id"])
        idx += 1

    # If clean pool slightly short of flawed, trim non-guideline flawed to maintain EXACT 50/50!
    if len(kept_clean) < len(kept_flawed):
        deficit = len(kept_flawed) - len(kept_clean)
        trimmed = []
        for it in reversed(kept_flawed):
            if deficit > 0 and it[0]["answer"]["category"] not in ("guideline_violation", "other"):
                deficit -= 1
                flawed_counts[it[0]["answer"]["category"]] -= 1
                continue
            trimmed.append(it)
        kept_flawed = list(reversed(trimmed))

    assert len(kept_clean) == len(kept_flawed), f"Not 50/50: {len(kept_clean)} clean vs {len(kept_flawed)} flawed"
    all_kept = kept_clean + kept_flawed
    rng.shuffle(all_kept)

    # Split 95/5 strictly by pair_id
    by_pair: dict[str, list] = defaultdict(list)
    for item in all_kept:
        pid = str((item[0].get("metadata") or {}).get("pair_id") or item[0]["id"])
        by_pair[pid].append(item)
    pair_keys = sorted(by_pair)
    rng.shuffle(pair_keys)
    n_eval_pairs = max(1, int(round(len(pair_keys) * 0.05)))
    eval_pair_set = set(pair_keys[:n_eval_pairs])
    eval_items = [it for k in pair_keys if k in eval_pair_set for it in by_pair[k]]
    train_items = [it for k in pair_keys if k not in eval_pair_set for it in by_pair[k]]

    rep_single, rep_exp = build_replay_keepall(replay_path)
    rep_pids = sorted({r["parent_id"] for r in rep_single})
    rng.shuffle(rep_pids)
    eval_rep_pids = set(rep_pids[: max(4, int(round(len(rep_pids) * 0.05)))])

    train_1row = [it[1] for it in train_items] + [r for r in rep_single if r["parent_id"] not in eval_rep_pids]
    eval_1row = [it[1] for it in eval_items] + [r for r in rep_single if r["parent_id"] in eval_rep_pids]
    train_exp = [r for it in train_items for r in it[2]] + [r for r in rep_exp if r["parent_id"] not in eval_rep_pids]
    eval_exp = [r for it in eval_items for r in it[2]] + [r for r in rep_exp if r["parent_id"] in eval_rep_pids]
    for lst in (train_1row, eval_1row, train_exp, eval_exp):
        rng.shuffle(lst)

    assert not ({r["parent_id"] for r in train_1row} & {r["parent_id"] for r in eval_1row})
    assert not ({r["pair_id"] for r in train_1row} & {r["pair_id"] for r in eval_1row})

    from datasets import Dataset, DatasetDict

    for tag, tr, ev in (("keepall_1row", train_1row, eval_1row), ("keepall_exp", train_exp, eval_exp)):
        dsd = DatasetDict({"train": Dataset.from_list(tr), "test": Dataset.from_list(ev)})
        dsd.save_to_disk(str(args.out_dir / f"sft_v7_{tag}_arrow"))

    teachers = Counter(f"{it[0]['provider']}:{it[0]['model']}" for it in all_kept)
    stats = {
        "carry_all_reasoning": True,
        "kept_episodes_total": len(all_kept),
        "kept_episodes_clean": len(kept_clean),
        "kept_episodes_clean_docker": len(accepted_clean_docker),
        "kept_gv_clean_twins": gv_twins_kept,
        "kept_episodes_flawed": len(kept_flawed),
        "flawed_by_family": flawed_counts,
        "gv_subtypes_kept": dict(sorted(gv_subtype_kept.items())),
        "accepted_pool_flawed": {k: len(v) for k, v in sorted(accepted_flawed.items())},
        "train_1row_rows": len(train_1row),
        "eval_1row_rows": len(eval_1row),
        "train_exp_rows": len(train_exp),
        "eval_exp_rows": len(eval_exp),
        "replay_episodes": len(rep_single),
        "teachers": dict(teachers),
        "rejected_reasons": dict(rejected.most_common(25)),
    }
    stats_path = args.out_dir / "sft_v7_stats.json"
    stats_path.write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    (REPO_ROOT / "halo-private/competition/results/phase2_v7").mkdir(parents=True, exist_ok=True)
    (REPO_ROOT / "halo-private/competition/results/phase2_v7/sft_v7_stats.json").write_text(
        json.dumps(stats, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(stats, indent=2), flush=True)


if __name__ == "__main__":
    main()
