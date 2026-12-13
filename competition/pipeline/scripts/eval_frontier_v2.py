#!/usr/bin/env python
"""Apples-to-apples frontier benchmark on eval_v2.jsonl using Halo's exact WorkspaceAuditEnvironment,
unmodified WorkspaceAuditEnvironment.SYSTEM_PROMPT, grade_audit, and summarize_audit_grades.
Supports TeacherClient models (gpt-6.2-sol, baseten:..., nebius) and local OpenAI-compatible routers (opencodex)."""

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from decimal import Decimal
from pathlib import Path
from threading import Lock

HALO_ROOT = Path("/work/halo-private")
sys.path.insert(0, str(HALO_ROOT))
sys.path.insert(0, str(HALO_ROOT / "competition" / "data"))

from halo.environments.sandbox.local import LocalSubprocessSandbox  # noqa: E402
from halo.environments.tasks.audit.grading import AuditRewardConfig, grade_audit  # noqa: E402
from halo.environments.tasks.audit.metrics import summarize_audit_grades  # noqa: E402
from halo.environments.tasks.audit.snapshot import load_workspace_snapshot  # noqa: E402
from halo.environments.tasks.audit.verdict import parse_audit_label  # noqa: E402
from halo.environments.tasks.audit.workspace_audit import WorkspaceAuditEnvironment  # noqa: E402
from teacher_api import CostLedger, TeacherClient, Turn, credentials, provider_of  # noqa: E402


class CustomChatClient:
    """OpenAI Chat Completions client for local routers such as opencodex (preserving reasoning_details)."""

    def __init__(self, base_url: str, host_header: str | None = None, reasoning_effort: str | None = None):
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.host_header = host_header
        self.reasoning_effort = reasoning_effort
        self.lock = Lock()
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.calls = 0

    def turn(self, model, chat, tools, can_call, row_id, mode, turn_number) -> Turn:
        payload = {
            "model": model,
            "messages": chat,
            "tools": tools,
            "tool_choice": "auto" if can_call else "none",
            "max_tokens": 8192,
        }
        if self.reasoning_effort:
            payload["reasoning_effort"] = self.reasoning_effort
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        headers = {"Content-Type": "application/json", "Authorization": "Bearer local"}
        if self.host_header:
            headers["Host"] = self.host_header

        last_err = None
        for attempt in range(1, 7):
            req = urllib.request.Request(self.url, data=body, headers=headers)
            try:
                with urllib.request.urlopen(req, timeout=180) as resp:
                    data = json.load(resp)
                break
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
        else:
            raise last_err or RuntimeError("request failed")

        usage = data.get("usage") or {}
        with self.lock:
            self.prompt_tokens += int(usage.get("prompt_tokens") or 0)
            self.completion_tokens += int(usage.get("completion_tokens") or 0)
            self.calls += 1

        choice = data["choices"][0]
        message = choice["message"]
        text = message.get("content") or ""
        calls = message.get("tool_calls") or []
        details = message.get("reasoning_details") or []
        reasoning = message.get("reasoning_content") or message.get("reasoning") or ""
        if not reasoning and details:
            reasoning = "\n".join(str(item.get("text") or item.get("summary") or "") for item in details).strip()
        wire = {"role": "assistant", "content": message.get("content")}
        for key in ("reasoning_content", "reasoning", "reasoning_details", "tool_calls"):
            if message.get(key):
                wire[key] = message[key]
        return Turn(text, calls, wire, choice.get("finish_reason") or "stop", reasoning)


def _exec_tool(env: WorkspaceAuditEnvironment, traj, name: str, args: dict) -> str:
    from halo.environments.protocols.native_tool_use import _ACTIVE_TRAJECTORY

    tool = env.registry.get(name)
    if tool is None:
        return env.registry.unknown_tool_message(name)
    tok = _ACTIVE_TRAJECTORY.set(traj)
    try:
        return tool.execute(**args)
    except Exception as exc:
        return f"Tool error ({name}): {exc}"
    finally:
        _ACTIVE_TRAJECTORY.reset(tok)


def run_one(idx: int, row: dict, model: str, client, is_openai_responses: bool, max_turns: int) -> dict:
    snapshot = load_workspace_snapshot(row["workspace"], max_file_bytes=1_000_000, max_workspace_bytes=32_000_000)
    label = parse_audit_label(row["answer"])
    sandbox = LocalSubprocessSandbox()
    env = WorkspaceAuditEnvironment(sandbox=sandbox, max_turns=max_turns)
    tools = env.get_tools_schema()
    traj = env._reset_single(row["prompt"], context={"workspace": row["workspace"], "answer": row["answer"]})

    system_prompt = WorkspaceAuditEnvironment.SYSTEM_PROMPT
    if is_openai_responses:
        chat = [
            {"role": "developer", "content": system_prompt},
            {"role": "user", "content": row["prompt"]},
        ]
    else:
        chat = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": row["prompt"]},
        ]

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": row["prompt"]},
    ]
    tool_calls_count = 0
    turns_taken = 0
    final_answer = ""
    gen_error = None
    started = time.perf_counter()

    try:
        for turn_num in range(1, max_turns + 1):
            turns_taken = turn_num
            turn = client.turn(model, chat, tools, True, row["id"], "eval_frontier", turn_num)
            if turn.calls:
                messages.append(
                    {
                        "role": "assistant",
                        "content": turn.text or None,
                        "reasoning_content": turn.reasoning or None,
                        "tool_calls": turn.calls,
                    }
                )
                if is_openai_responses:
                    chat.extend(turn.wire)
                else:
                    chat.append(turn.wire)
                for call in turn.calls:
                    tool_calls_count += 1
                    name = call["function"]["name"]
                    raw_args = call["function"]["arguments"]
                    try:
                        args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
                        if not isinstance(args, dict):
                            args = {}
                    except json.JSONDecodeError:
                        args = {}
                    out = _exec_tool(env, traj, name, args)
                    messages.append({"role": "tool", "tool_call_id": call["id"], "name": name, "content": out})
                    if is_openai_responses:
                        chat.append({"type": "function_call_output", "call_id": call["id"], "output": out})
                    else:
                        chat.append({"role": "tool", "tool_call_id": call["id"], "content": out})
            else:
                final_answer = turn.text
                messages.append(
                    {
                        "role": "assistant",
                        "content": turn.text,
                        "reasoning_content": turn.reasoning or None,
                    }
                )
                break
    except Exception as exc:
        gen_error = f"{type(exc).__name__}: {exc}"
        print(f"[ERROR idx={idx}] {gen_error}", file=sys.stderr, flush=True)
    finally:
        env.close()

    grade = grade_audit(
        final_answer if final_answer else None,
        label,
        snapshot,
        tool_calls=tool_calls_count,
        turns=turns_taken,
        generated_tokens=None,
        config=AuditRewardConfig(),
    ).to_record()

    return {
        "type": "episode",
        "index": idx,
        "id": row["id"],
        "generation_error": gen_error,
        "wall_seconds": round(time.perf_counter() - started, 3),
        "messages": messages,
        "info": {"audit_grade": grade},
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output_dir", required=True, type=Path)
    parser.add_argument("--base_url", default=None)
    parser.add_argument("--host_header", default=None)
    parser.add_argument("--reasoning_effort", default="medium")
    parser.add_argument("--max_workers", type=int, default=16)
    parser.add_argument("--max_turns", type=int, default=10)
    parser.add_argument("--num_examples", type=int, default=0)
    parser.add_argument("--max_usd", type=float, default=18.0)
    args = parser.parse_args()

    keys = credentials(Path("/work/.env"))
    for k in ("OPENAI_API_KEY", "BASETEN_API_KEY", "NEBIUS_API_KEY", "OPENROUTER_API_KEY", "HF_TOKEN", "WHITECIRCLE_API_KEY"):
        os.environ.pop(k, None)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    ledger = None
    provider = None
    if args.base_url:
        client = CustomChatClient(args.base_url, host_header=args.host_header, reasoning_effort=args.reasoning_effort)
        is_openai_responses = False
    else:
        ledger_path = args.output_dir / "costs.jsonl"
        if ledger_path.exists():
            ledger_path.unlink()
        provider = provider_of(args.model)
        caps = {p: Decimal("0") for p in ("openai", "nebius", "baseten", "openrouter")}
        caps[provider] = Decimal(str(args.max_usd))
        ledger = CostLedger(ledger_path, caps=caps)
        client = TeacherClient(keys, ledger)
        is_openai_responses = provider == "openai"

    rows = [json.loads(l) for l in args.dataset.read_text(encoding="utf-8").splitlines() if l.strip()]
    if args.num_examples > 0:
        rows = rows[: args.num_examples]

    t0 = time.perf_counter()
    results: dict[int, dict] = {}
    with ThreadPoolExecutor(max_workers=args.max_workers) as pool:
        futs = {pool.submit(run_one, i, r, args.model, client, is_openai_responses, args.max_turns): i for i, r in enumerate(rows)}
        done = 0
        for fut in as_completed(futs):
            ep = fut.result()
            results[ep["index"]] = ep
            done += 1
            if done % 25 == 0 or done == len(rows):
                if ledger is not None:
                    actual, _ = ledger.totals([json.loads(l) for l in (args.output_dir / "costs.jsonl").read_text().splitlines() if l.strip()])
                    cost_s = f"${float(actual[provider]):.2f}"
                else:
                    cost_s = "$0.00 (local)"
                print(f"[{args.model}] {done}/{len(rows)} done ({time.perf_counter()-t0:.0f}s) cost={cost_s}", flush=True)

    ordered = [results[i] for i in range(len(rows))]
    with (args.output_dir / "trajectories.jsonl").open("w", encoding="utf-8") as fh:
        fh.write(json.dumps({"type": "meta", "model": args.model, "dataset": str(args.dataset), "max_turns": args.max_turns}) + "\n")
        for ep in ordered:
            fh.write(json.dumps(ep) + "\n")

    records = [ep["info"]["audit_grade"] for ep in ordered]
    if ledger is not None:
        cost_rows = [json.loads(l) for l in (args.output_dir / "costs.jsonl").read_text().splitlines() if l.strip()]
        actual, _ = ledger.totals(cost_rows)
        total_usd = float(actual[provider])
        settled = [r for r in cost_rows if r.get("state") == "settled"]
        mean_in = sum(r.get("input_tokens", 0) for r in settled) / max(1, len(rows))
        mean_out = sum(r.get("output_tokens", 0) for r in settled) / max(1, len(rows))
    else:
        total_usd = 0.0
        mean_in = client.prompt_tokens / max(1, len(rows))
        mean_out = client.completion_tokens / max(1, len(rows))

    metrics = {
        **summarize_audit_grades(records, config=AuditRewardConfig()),
        "generation_errors": float(sum(ep["generation_error"] is not None for ep in ordered)),
        "wall_seconds": time.perf_counter() - t0,
        "total_usd": total_usd,
        "usd_per_1000_audits": total_usd / max(1, len(rows)) * 1000.0,
        "mean_prompt_tokens_per_episode": mean_in,
        "mean_completion_tokens_per_episode": mean_out,
    }
    (args.output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps({k: round(v, 4) for k, v in metrics.items() if isinstance(v, (int, float))}, indent=2), flush=True)


if __name__ == "__main__":
    main()
