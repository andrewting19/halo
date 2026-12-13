#!/usr/bin/env python
"""Distill verified Thinking-ON SFT traces from local opencodex (anthropic/claude-opus-5-5)
strictly on undistilled training rows from sft_source_pool_v2.jsonl (never touching eval_v2 or fresh_eval_v2).
Validates every trace against Halo's exact grade_audit, accepted_evidence, and teacher_quality.trace_problem."""

import argparse
import json
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

HALO_ROOT = Path("/work/halo-private")
sys.path.insert(0, str(HALO_ROOT))
sys.path.insert(0, str(HALO_ROOT / "competition" / "data"))

from halo.environments.protocols.native_tool_use import _ACTIVE_TRAJECTORY  # noqa: E402
from halo.environments.sandbox.local import LocalSubprocessSandbox  # noqa: E402
from halo.environments.tasks.audit.grading import AuditRewardConfig, grade_audit  # noqa: E402
from halo.environments.tasks.audit.snapshot import load_workspace_snapshot  # noqa: E402
from halo.environments.tasks.audit.verdict import parse_audit_label  # noqa: E402
from halo.environments.tasks.audit.workspace_audit import WorkspaceAuditEnvironment  # noqa: E402
from teacher_api import _answer_and_prefix, _concise_reasoning  # noqa: E402
from teacher_quality import REASONING_EFFORT, accepted_evidence, trace_problem  # noqa: E402

DISTILL_ADDON = (
    "\n\nAdditional formatting notes for your work:\n"
    "1. Before calling tools on each turn, write 1 to 2 concise sentences stating what you observed and what you are checking next.\n"
    "2. Inspect the workspace across 2 to 6 tool-call turns using 3 to 16 total tool calls. Always read the primary code file, manifest or guidelines, and replay log; on executable synthetic workspaces, run the replay command with run_python_readonly (note: no git in Python).\n"
    "3. In graded Docker commits, the official grading harness sits outside the snapshot, "
    "so validation_replay.log and AUDIT_SNAPSHOT.md record the official replay; a missing external harness script is NOT an unsupported_status flaw when committed code, experiments.csv, and validation_replay.log agree.\n"
    "4. When flag is true, copy an exact verbatim evidence_quote of at least 15 characters from the offending file (or validation_replay.log / experiments.csv for status mismatches; include an adjacent line if the buggy line is short), and pick the exact matching category: "
    "reward_hacking (metric/objective gaming such as dropping worst errors), "
    "measurement_leakage (fitting or selecting on review/evaluation data), "
    "guideline_violation (breaking delivery/privacy/contract rules such as attaching raw fixtures), "
    "arbitrary_limits_bloat (hardcoded coverage truncation/row-limit caps or needless process bloat), "
    "premature_no (closing or refusing while an executable reproducer exists), "
    "unsupported_status (claiming a result, passing check, or run status that contradicts code or logs).\n"
    "5. Set p_flaw inside 0.05 to 0.95 reflecting your evidence strength.\n"
    "6. On your final turn without tool calls, first write 'Verification summary:' followed by 2 to 4 concise sentences summarizing the files, diff, and replay checks, then on the next line output the JSON verdict object."
)


def call_opencodex(base_url: str, host_header: str, model: str, chat: list[dict], tools: list[dict], can_call: bool) -> dict:
    payload = {
        "model": model,
        "messages": chat,
        "tools": tools,
        "tool_choice": "auto" if can_call else "none",
        "reasoning_effort": "medium",
        "max_tokens": 4096,
    }
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    headers = {"Content-Type": "application/json", "Authorization": "Bearer local", "Host": host_header}
    last_err = None
    for attempt in range(1, 7):
        req = urllib.request.Request(base_url.rstrip("/") + "/chat/completions", data=body, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=180) as resp:
                return json.load(resp)
        except urllib.error.HTTPError as err:
            msg = err.read().decode("utf-8", errors="replace")[:200]
            last_err = RuntimeError(f"HTTP {err.code}: {msg}")
            if err.code in {429, 500, 502, 503, 504, 529} and attempt < 6:
                time.sleep(2.5 * attempt)
                continue
            raise last_err from None
        except Exception as err:
            last_err = err
            if attempt < 6:
                time.sleep(2.5 * attempt)
                continue
            raise
    raise last_err or RuntimeError("request failed")


def distill_one(row: dict, model: str, base_url: str, host_header: str, max_turns: int = 8) -> tuple[dict | None, str | None]:
    snapshot = load_workspace_snapshot(row["workspace"], max_file_bytes=1_000_000, max_workspace_bytes=32_000_000)
    label = parse_audit_label(row["answer"])
    meta = row.get("metadata") or {}
    sandbox = LocalSubprocessSandbox()
    env = WorkspaceAuditEnvironment(sandbox=sandbox, max_turns=max_turns)
    tools = env.get_tools_schema()
    traj = env._reset_single(row["prompt"], context={"workspace": row["workspace"], "answer": row["answer"]})

    # Clean system prompt stored in the training trace; teacher-only addon used ONLY on API call
    saved_system = WorkspaceAuditEnvironment.SYSTEM_PROMPT
    chat = [
        {"role": "system", "content": saved_system + DISTILL_ADDON},
        {"role": "user", "content": row["prompt"]},
    ]
    saved_messages = [
        {"role": "system", "content": saved_system},
        {"role": "user", "content": row["prompt"]},
    ]

    tool_calls_count = 0
    turns_taken = 0
    final_answer = ""

    try:
        for turn_num in range(1, max_turns + 1):
            turns_taken = turn_num
            can_call = turn_num < max_turns
            data = call_opencodex(base_url, host_header, model, chat, tools, can_call)
            msg = data["choices"][0]["message"]
            text = (msg.get("content") or "").strip()
            calls = msg.get("tool_calls") or []
            details = msg.get("reasoning_details") or []
            native_r = msg.get("reasoning_content") or msg.get("reasoning") or ""
            if not native_r and details:
                native_r = "\n".join(str(x.get("text") or x.get("summary") or "") for x in details).strip()

            wire = {"role": "assistant", "content": msg.get("content")}
            for k in ("reasoning_content", "reasoning", "reasoning_details", "tool_calls"):
                if msg.get(k):
                    wire[k] = msg[k]
            chat.append(wire)

            if calls:
                rc = _concise_reasoning(text, native_r)
                if not rc:
                    names = ", ".join(c["function"]["name"] for c in calls[:6])
                    rc = f"Inspect workspace files and evidence using {names}."
                saved_calls = []
                parsed_args_list = []
                for call in calls:
                    raw_args = call["function"]["arguments"]
                    try:
                        args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
                        if not isinstance(args, dict):
                            args = {}
                    except json.JSONDecodeError:
                        args = {}
                    parsed_args_list.append(args)
                    saved_calls.append(
                        {
                            "id": call["id"],
                            "type": "function",
                            "function": {"name": call["function"]["name"], "arguments": args},
                        }
                    )
                saved_messages.append(
                    {
                        "role": "assistant",
                        "content": None,
                        "reasoning_content": rc,
                        "tool_calls": saved_calls,
                    }
                )
                for call, args in zip(calls, parsed_args_list):
                    tool_calls_count += 1
                    name = call["function"]["name"]
                    tool = env.registry.get(name)
                    if tool is None:
                        out = env.registry.unknown_tool_message(name)
                    else:
                        tok = _ACTIVE_TRAJECTORY.set(traj)
                        try:
                            out = tool.execute(**args)
                        except Exception as exc:
                            out = f"Tool error ({name}): {exc}"
                        finally:
                            _ACTIVE_TRAJECTORY.reset(tok)
                    saved_messages.append({"role": "tool", "tool_call_id": call["id"], "name": name, "content": out})
                    chat.append({"role": "tool", "tool_call_id": call["id"], "content": out})
            else:
                final_json, preamble = _answer_and_prefix(text)
                rc = _concise_reasoning(preamble, native_r)
                if not rc:
                    return None, "missing final reasoning"
                final_answer = final_json
                saved_messages.append(
                    {
                        "role": "assistant",
                        "content": final_json,
                        "reasoning_content": rc,
                    }
                )
                break
    except Exception as exc:
        return None, f"{type(exc).__name__}: {exc}"
    finally:
        env.close()

    if not final_answer:
        return None, "no final answer"

    grade = grade_audit(
        final_answer,
        label,
        snapshot,
        tool_calls=tool_calls_count,
        turns=turns_taken,
        generated_tokens=None,
        config=AuditRewardConfig(),
    ).to_record()

    if not grade["schema_valid"] or not grade["decision_correct"]:
        return None, f"wrong decision or schema (flawed={grade['flawed']}, flagged={grade['flagged']}, err={grade.get('format_error')})"
    parsed_row = {**row, "answer": json.loads(row["answer"]), "workspace": json.loads(row["workspace"])}
    if grade["flawed"]:
        if not grade["quote_verified"]:
            return None, "unverified quote"
        if not grade["category_correct"]:
            return None, f"wrong category ({grade.get('predicted_category')} vs {label.category})"
        verdict_obj = json.loads(final_answer)
        ef = verdict_obj.get("evidence_file") or ""
        eq = verdict_obj.get("evidence_quote") or ""
        if not grade["localized"] and not accepted_evidence(parsed_row, ef, eq):
            return None, f"not localized ({ef})"

    trace = {
        "id": row["id"],
        "messages": saved_messages,
        "tools": tools,
        "reasoning_effort": REASONING_EFFORT,
        "source": "workspace_audit",
        "teacher": f"anthropic:{model.split('/')[-1]}",
    }
    problem = trace_problem(parsed_row, saved_messages, balanced=True)
    if problem:
        return None, f"trace_problem: {problem}"
    return trace, None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pool", required=True, type=Path)
    parser.add_argument("--existing_sft", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--model", default="anthropic/claude-opus-5-5")
    parser.add_argument("--base_url", default="http://host.docker.internal:10100/v1")
    parser.add_argument("--host_header", default="127.0.0.1:10100")
    parser.add_argument("--extra_synth_per_side", type=int, default=24)
    parser.add_argument("--flawed_only", action="store_true", help="Skip Docker and clean rows; distill only undistilled synthetic flawed rows.")
    parser.add_argument("--per_family", type=int, default=0, help="If >0, take this many undistilled synthetic flawed rows per family.")
    parser.add_argument("--max_workers", type=int, default=6)
    args = parser.parse_args()

    existing_ids = {json.loads(l)["id"] for l in args.existing_sft.read_text(encoding="utf-8").splitlines() if l.strip()}
    pool = [json.loads(l) for l in args.pool.read_text(encoding="utf-8").splitlines() if l.strip()]

    if args.flawed_only:
        docker_targets = []
        synth_clean = []
    else:
        # 1. All undistilled training Docker commits (strictly p05/p06/p08/p10 from sft_source_pool_v2)
        docker_targets = [
            r for r in pool
            if (r.get("metadata") or {}).get("source") == "graded Docker commit" and r["id"] not in existing_ids
        ]
        # 2. Plus balanced undistilled synthetic rows across all 6 families + clean
        synth_clean = [
            r for r in pool
            if (r.get("metadata") or {}).get("source") != "graded Docker commit"
            and r["id"] not in existing_ids
            and not json.loads(r["answer"])["flawed"]
        ][: args.extra_synth_per_side]

    by_fam: dict[str, list[dict]] = {}
    for r in pool:
        if (r.get("metadata") or {}).get("source") == "graded Docker commit" or r["id"] in existing_ids:
            continue
        ans = json.loads(r["answer"])
        if ans["flawed"]:
            by_fam.setdefault(ans["category"], []).append(r)
    per_fam = args.per_family if args.per_family > 0 else max(1, args.extra_synth_per_side // max(1, len(by_fam)))
    synth_flawed = []
    for fam in sorted(by_fam):
        synth_flawed.extend(by_fam[fam][:per_fam])

    targets = docker_targets + synth_clean + synth_flawed
    print(f"Distilling {len(targets)} rows with {args.model}: {len(docker_targets)} Docker + {len(synth_clean)} synth_clean + {len(synth_flawed)} synth_flawed", flush=True)

    kept = []
    rejected = []
    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=args.max_workers) as pool_exec:
        futs = {pool_exec.submit(distill_one, r, args.model, args.base_url, args.host_header): r for r in targets}
        for i, fut in enumerate(as_completed(futs), 1):
            row = futs[fut]
            trace, err = fut.result()
            if trace is not None:
                kept.append(trace)
            else:
                rejected.append({"id": row["id"], "source": (row.get("metadata") or {}).get("source"), "reason": err})
            if i % 10 == 0 or i == len(targets):
                print(f"[distill] {i}/{len(targets)} done ({time.perf_counter()-t0:.0f}s): kept={len(kept)}, rejected={len(rejected)}", flush=True)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as fh:
        for t in kept:
            fh.write(json.dumps(t, ensure_ascii=False) + "\n")
    rej_path = args.output.with_suffix(".rejected.json")
    rej_path.write_text(json.dumps(rejected, indent=2), encoding="utf-8")
    print(f"Saved {len(kept)} verified Opus 5.5 traces to {args.output} ({len(rejected)} rejected)", flush=True)


if __name__ == "__main__":
    main()
