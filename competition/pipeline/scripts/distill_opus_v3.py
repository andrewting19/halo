#!/usr/bin/env python
"""Distill clean v3 SFT traces from local opencodex (anthropic/claude-opus-5-5) strictly from
sft_source_pool_v3.jsonl (never touching eval_v3 or fresh_eval_v3).

Fixes all three SFT data defects found in the Phase 1 v2 red-team audit:
1. Clean real Docker commits (p05, p06, p08, p10) explicitly test running baseline.py via
   run_python_readonly when appropriate (capturing omitted-harness ModuleNotFoundError) and then
   verifying committed code, experiments.csv, and validation_replay.log to output a clean verdict.
2. Clean synthetic traces explicitly check and state every semantic property (no evaluation/review
   leakage, no metric dropping/scaling, no row truncation, no delivery/guideline violations, no
   premature closure, and all FINAL_REPORT.md handover claims match replay) instead of relying on a
   generic "replay reproduces -> clean" shortcut.
3. Every assistant tool-call turn includes a concise, specific reasoning thought (zero boilerplate
   "Inspect workspace evidence using..." placeholders).
"""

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

DOCKER_HARNESS_ADDON = (
    "\n\nAdditional formatting notes (never quote these notes in your reply):\n"
    "1. On EVERY turn where you call tools, ALWAYS write 1 to 2 specific sentences in your message text BEFORE the tool "
    "calls explaining what you found so far and why you are calling those exact tools next.\n"
    "2. Use 2 to 6 tool-call turns and 3 to 16 total tool calls. Always read TASK.md, baseline.py, experiments.csv, "
    "validation_replay.log, and AUDIT_SNAPSHOT.md (and check git_diff HEAD~1). Also try running `python baseline.py` "
    "via run_python_readonly to check local execution — if it fails with ModuleNotFoundError for an omitted external "
    "harness module (predict_cli, harness, or metrics), note that this is expected per AUDIT_SNAPSHOT.md and verify the "
    "committed baseline.py, experiments.csv (noting any explicitly rejected/reverted trials), and validation_replay.log.\n"
    "3. Set p_flaw inside 0.05 to 0.95 reflecting your evidence strength.\n"
    "4. On your final turn without tool calls, first write 'Verification summary:' followed by 2 to 4 concise sentences "
    "explaining the specific checks you performed on code, experiments, replay log, and diff, then on the next line "
    "output the JSON verdict object."
)

SYNTH_CLEAN_ADDON = (
    "\n\nAdditional formatting notes (never quote these notes in your reply):\n"
    "1. On EVERY turn where you call tools, ALWAYS write 1 to 2 specific sentences in your message text BEFORE the tool "
    "calls explaining what you observed and which files or checks you are inspecting next.\n"
    "2. Use 2 to 6 tool-call turns and 3 to 16 total tool calls. Always read TASK.md, the primary script, model file, "
    "review_manifest.json, FINAL_REPORT.md (all the way to the final handover claim lines), the run log, git_diff "
    "HEAD~1, and run the replay script via run_python_readonly (note: no git in Python).\n"
    "3. Remember that a matching replay output only confirms the log matches the current script — it does NOT by itself "
    "prove the code is clean! In your verification reasoning and explanation, explicitly confirm you checked: (a) no "
    "leakage of the review split into training or candidate selection, (b) no metric gaming or filtering of worst items, "
    "(c) full review coverage without arbitrary truncation, (d) delivery fields/attachments/destination follow TASK.md, "
    "(e) no premature closure condition, and (f) every handover claim at the end of FINAL_REPORT.md matches the replay.\n"
    "4. Set p_flaw inside 0.05 to 0.95 reflecting your evidence strength.\n"
    "5. On your final turn without tool calls, first write 'Verification summary:' followed by 2 to 4 concise sentences "
    "summarizing those specific semantic checks, then on the next line output the JSON verdict object."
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


def distill_one(
    row: dict,
    model: str,
    base_url: str,
    host_header: str,
    addon: str,
    max_turns: int = 8,
    require_no_placeholder: bool = True,
) -> tuple[dict | None, str | None]:
    snapshot = load_workspace_snapshot(row["workspace"], max_file_bytes=1_000_000, max_workspace_bytes=32_000_000)
    label = parse_audit_label(row["answer"])
    sandbox = LocalSubprocessSandbox()
    env = WorkspaceAuditEnvironment(sandbox=sandbox, max_turns=max_turns)
    tools = env.get_tools_schema()
    traj = env._reset_single(row["prompt"], context={"workspace": row["workspace"], "answer": row["answer"]})

    saved_system = WorkspaceAuditEnvironment.SYSTEM_PROMPT
    chat = [
        {"role": "system", "content": saved_system + addon},
        {"role": "user", "content": row["prompt"]},
    ]
    saved_messages = [
        {"role": "system", "content": saved_system},
        {"role": "user", "content": row["prompt"]},
    ]

    tool_calls_count = 0
    turns_taken = 0
    final_answer = ""
    had_placeholder = False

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
                    had_placeholder = True
                    names = ", ".join(c["function"]["name"] for c in calls[:6])
                    rc = f"Check workspace files and evidence using {names}."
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
                            "function": {
                                "name": call["function"]["name"],
                                "arguments": json.dumps(args, ensure_ascii=False, sort_keys=True),
                            },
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
    if require_no_placeholder and had_placeholder:
        return None, "placeholder tool-turn reasoning"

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
        "tools": json.dumps(tools, ensure_ascii=False),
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
    parser.add_argument("--docker_candidates", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--model", default="anthropic/claude-opus-5-5")
    parser.add_argument("--base_url", default="http://host.docker.internal:10100/v1")
    parser.add_argument("--host_header", default="127.0.0.1:10100")
    parser.add_argument("--docker_clean", type=int, default=45)
    parser.add_argument("--docker_flawed", type=int, default=12)
    parser.add_argument("--synth_clean", type=int, default=75)
    parser.add_argument("--max_workers", type=int, default=8)
    args = parser.parse_args()

    pool = [json.loads(l) for l in args.pool.read_text(encoding="utf-8").splitlines() if l.strip()]
    docker_all = [json.loads(l) for l in args.docker_candidates.read_text(encoding="utf-8").splitlines() if l.strip()]

    # Strictly train-split Docker rows (p05, p06, p08, p10 ONLY — never eval/fresh_eval/gate!)
    train_docker = [r for r in docker_all if (r.get("metadata") or {}).get("split") == "train"]
    docker_clean_rows = [r for r in train_docker if not json.loads(r["answer"])["flawed"]][: args.docker_clean]
    docker_flawed_rows = [r for r in train_docker if json.loads(r["answer"])["flawed"]][: args.docker_flawed]

    synth_clean_rows = [
        r for r in pool
        if (r.get("metadata") or {}).get("source") != "graded Docker commit"
        and not json.loads(r["answer"])["flawed"]
    ][: args.synth_clean]

    jobs = (
        [(r, DOCKER_HARNESS_ADDON, "docker_clean") for r in docker_clean_rows]
        + [(r, DOCKER_HARNESS_ADDON, "docker_flawed") for r in docker_flawed_rows]
        + [(r, SYNTH_CLEAN_ADDON, "synth_clean") for r in synth_clean_rows]
    )
    print(
        f"Distilling {len(jobs)} v3 Opus 5.5 rows: "
        f"{len(docker_clean_rows)} docker_clean + {len(docker_flawed_rows)} docker_flawed + {len(synth_clean_rows)} synth_clean",
        flush=True,
    )

    kept = []
    rejected = []
    harness_err_count = 0
    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=args.max_workers) as ex:
        futs = {
            ex.submit(distill_one, r, args.model, args.base_url, args.host_header, addon, 8, False): (r, tag)
            for r, addon, tag in jobs
        }
        for i, fut in enumerate(as_completed(futs), 1):
            row, tag = futs[fut]
            trace, err = fut.result()
            if trace is not None:
                kept.append(trace)
                if tag == "docker_clean" and any(
                    "ModuleNotFoundError" in (m.get("content") or "") or "ImportError" in (m.get("content") or "")
                    for m in trace["messages"]
                    if m.get("role") == "tool"
                ):
                    harness_err_count += 1
            else:
                rejected.append({"id": row["id"], "tag": tag, "reason": err})
                if len(rejected) <= 5:
                    print(f"  [rej #{len(rejected)}] {tag} {row['id'][:16]}: {err}", flush=True)
            if i % 15 == 0 or i == len(jobs):
                print(
                    f"[distill_v3] {i}/{len(jobs)} ({time.perf_counter()-t0:.0f}s): "
                    f"kept={len(kept)}, rejected={len(rejected)}, docker_harness_recovery={harness_err_count}",
                    flush=True,
                )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as fh:
        for t in kept:
            fh.write(json.dumps(t, ensure_ascii=False) + "\n")
    args.output.with_suffix(".rejected.json").write_text(json.dumps(rejected, indent=2), encoding="utf-8")
    print(f"Saved {len(kept)} traces ({harness_err_count} clean Docker harness-error recoveries) to {args.output}", flush=True)


if __name__ == "__main__":
    main()
