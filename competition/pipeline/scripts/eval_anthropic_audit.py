#!/usr/bin/env python3
"""Apples-to-apples Anthropic Messages API evaluator using Halo's exact WorkspaceAuditEnvironment,
unmodified WorkspaceAuditEnvironment.SYSTEM_PROMPT, 5 read-only tools, grade_audit, and summarize_audit_grades.

Supports both labeled audit datasets (eval_v4.jsonl, fresh_eval_v4.jsonl) and unlabeled real-thread
workspace snapshots (computing exact mechanical verdict checks: schema_valid, evidence_file_exists,
quote_verified verbatim match, tool usage, latency, and exact cached/uncached USD cost).
"""

from __future__ import annotations

import argparse
import json
import os
import random
import subprocess
import sys
import tempfile
import time
import types
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from threading import Lock
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
HALO_ROOT = REPO_ROOT / "halo-private"


def _bootstrap_halo() -> None:
    """Import Halo's pure-Python audit environment without requiring GPU packages (torch/transformers/ray)."""
    if "halo" not in sys.modules:
        halo_pkg = types.ModuleType("halo")
        halo_pkg.__path__ = [str(HALO_ROOT / "halo")]
        sys.modules["halo"] = halo_pkg
    if "halo.hardware" not in sys.modules:
        hw_mod = types.ModuleType("halo.hardware")
        hw_mod.available_cpu_count = lambda: os.cpu_count() or 1
        sys.modules["halo.hardware"] = hw_mod
    if "transformers" not in sys.modules:
        tf_mod = types.ModuleType("transformers")
        tf_mod.AutoTokenizer = object
        sys.modules["transformers"] = tf_mod
    if "ray" not in sys.modules:
        ray_mod = types.ModuleType("ray")
        ray_mod.__path__ = []
        ray_mod.remote = lambda *a, **k: (lambda x: x)
        ray_exc = types.ModuleType("ray.exceptions")
        ray_exc.RayActorError = Exception
        sys.modules["ray"] = ray_mod
        sys.modules["ray.exceptions"] = ray_exc
    if "torch" not in sys.modules:
        sys.modules["torch"] = types.ModuleType("torch")
    if str(HALO_ROOT) not in sys.path:
        sys.path.insert(0, str(HALO_ROOT))


_bootstrap_halo()

from halo.environments.protocols.native_tool_use import _ACTIVE_TRAJECTORY  # noqa: E402
from halo.environments.sandbox.base import SandboxExecutor  # noqa: E402
from halo.environments.sandbox.limits import build_program_env  # noqa: E402
from halo.environments.sandbox.results import SandboxResult  # noqa: E402
from halo.environments.tasks.audit.grading import AuditRewardConfig, grade_audit  # noqa: E402
from halo.environments.tasks.audit.metrics import summarize_audit_grades  # noqa: E402
from halo.environments.tasks.audit.snapshot import (  # noqa: E402
    load_workspace_snapshot,
    normalized_newlines,
)
from halo.environments.tasks.audit.verdict import (  # noqa: E402
    VerdictFormatError,
    parse_audit_label,
    parse_audit_verdict,
)
from halo.environments.tasks.audit.workspace_audit import WorkspaceAuditEnvironment  # noqa: E402

# Priority order per ~/.codex/skills/anthropic-api/SKILL.md: secondary orgs first, main org last.
ANTHROPIC_KEY_ENVS = (
    "ANTHROPIC_API_KEY_ANDREWCLAUDETING",
    "ANTHROPIC_API_KEY_ANDREWCODEXTING",
    "ANTHROPIC_API_KEY_ANDREWAGENTSTING",
    "ANTHROPIC_API_KEY_ANDREWTINGNYC",
    "ANTHROPIC_API_KEY",
)

# Exact Anthropic list prices (USD per 1M tokens).
# Haiku 5.5 has a >100K prompt-length tier; Opus 5.5 and Fable 5.2 use standard rates.
MODEL_PRICING: dict[str, dict[str, float]] = {
    "claude-haiku-5-5": {
        "input": 0.10,
        "output": 0.50,
        "cache_write_5m": 0.125,
        "cache_read": 0.01,
        "long_prompt_threshold": 100_000,
        "long_input": 0.50,
        "long_output": 2.50,
        "long_cache_write_5m": 0.625,
        "long_cache_read": 0.05,
    },
    "claude-opus-5-5": {
        "input": 4.00,
        "output": 20.00,
        "cache_write_5m": 5.00,
        "cache_read": 0.20,
    },
    "claude-fable-5-2": {
        "input": 8.00,
        "output": 40.00,
        "cache_write_5m": 10.00,
        "cache_read": 0.20,
    },
    "claude-sonnet-5-5": {
        "input": 3.00,
        "output": 15.00,
        "cache_write_5m": 3.75,
        "cache_read": 0.30,
    },
}


def compute_call_cost(model: str, usage: dict[str, Any]) -> tuple[float, float]:
    """Return (actual_cached_usd, uncached_equivalent_usd) for one Messages API call."""
    rates = MODEL_PRICING.get(model)
    if not rates:
        return 0.0, 0.0
    inp = int(usage.get("input_tokens") or 0)
    cw = int(usage.get("cache_creation_input_tokens") or 0)
    cr = int(usage.get("cache_read_input_tokens") or 0)
    out = int(usage.get("output_tokens") or 0)
    total_prompt = inp + cw + cr

    thresh = rates.get("long_prompt_threshold")
    if thresh and total_prompt > thresh:
        r_in = rates["long_input"]
        r_out = rates["long_output"]
        r_cw = rates["long_cache_write_5m"]
        r_cr = rates["long_cache_read"]
    else:
        r_in = rates["input"]
        r_out = rates["output"]
        r_cw = rates["cache_write_5m"]
        r_cr = rates["cache_read"]

    cached_usd = (inp * r_in + cw * r_cw + cr * r_cr + out * r_out) / 1_000_000.0
    uncached_usd = (total_prompt * r_in + out * r_out) / 1_000_000.0
    return cached_usd, uncached_usd


class CleanSubprocessSandbox(SandboxExecutor):
    """Cross-platform (macOS + Linux) read-only subprocess sandbox with zero secret env leakage."""

    def __init__(self, python_executable: str | None = None):
        self.python_executable = python_executable or sys.executable

    def run(
        self,
        code: str,
        *,
        stdin: str = "",
        timeout: float = 10.0,
        language: str = "python",
        files: dict[str, str] | None = None,
    ) -> SandboxResult:
        if language != "python":
            return SandboxResult(error=f"unsupported language: {language}")
        with tempfile.TemporaryDirectory(prefix="halo_audit_py_") as tmpdir:
            root = Path(tmpdir)
            if files:
                for rel, content in files.items():
                    target = (root / rel).resolve()
                    if not str(target).startswith(str(root.resolve())):
                        return SandboxResult(stderr=f"refused unsafe path: {rel}", returncode=1)
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_text(content, encoding="utf-8")
            script = root / "_audit_script.py"
            script.write_text(code, encoding="utf-8")
            env = build_program_env(tmpdir)
            env["PATH"] = os.environ.get("PATH", "/usr/bin:/bin")
            try:
                proc = subprocess.run(
                    [self.python_executable, str(script)],
                    input=stdin,
                    cwd=tmpdir,
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=timeout,
                )
                return SandboxResult(stdout=proc.stdout, stderr=proc.stderr, returncode=proc.returncode)
            except subprocess.TimeoutExpired as exc:
                return SandboxResult(
                    stdout=(exc.stdout or "") if isinstance(exc.stdout, str) else (exc.stdout or b"").decode("utf-8", "replace"),
                    stderr=(exc.stderr or "") if isinstance(exc.stderr, str) else (exc.stderr or b"").decode("utf-8", "replace"),
                    timed_out=True,
                )
            except Exception as exc:
                return SandboxResult(error=f"sandbox failure: {type(exc).__name__}: {exc}")

    def open_session(self, **kwargs):  # pragma: no cover
        raise NotImplementedError("WorkspaceAuditEnvironment only calls sandbox.run()")

    def close(self) -> None:
        return None


class AnthropicKeyPool:
    """Thread-safe Anthropic Messages API client with credit failover across Andrew's prepaid orgs."""

    def __init__(self, key_order: list[tuple[str, str]], max_usd: float):
        if not key_order:
            raise SystemExit("No Anthropic API keys found in environment.")
        self._keys = key_order
        self._idx = 0
        self._lock = Lock()
        self.max_usd = max_usd
        self.total_cached_usd = 0.0
        self.total_uncached_usd = 0.0
        self.total_calls = 0

    def budget_exceeded(self) -> bool:
        with self._lock:
            return self.total_cached_usd >= self.max_usd

    def _current(self) -> tuple[int, str, str]:
        with self._lock:
            if self._idx >= len(self._keys):
                raise RuntimeError("All Anthropic API keys exhausted credit balance.")
            name, key = self._keys[self._idx]
            return self._idx, name, key

    def _advance_from(self, failed_idx: int, reason: str) -> None:
        with self._lock:
            if self._idx == failed_idx:
                old_name = self._keys[self._idx][0]
                self._idx += 1
                nxt = self._keys[self._idx][0] if self._idx < len(self._keys) else "NONE"
                print(f"[anthropic] Key {old_name} exhausted ({reason}); switching to {nxt}", file=sys.stderr, flush=True)

    def create_message(self, payload: dict[str, Any], timeout: float = 240.0) -> dict[str, Any]:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        last_err: Exception | None = None
        for attempt in range(1, 9):
            idx, key_name, api_key = self._current()
            req = urllib.request.Request(
                "https://api.anthropic.com/v1/messages",
                data=body,
                headers={
                    "x-api-key": api_key,
                    "anthropic-version": "2023-06-01",
                    "content-type": "application/json",
                },
            )
            try:
                with urllib.request.urlopen(req, timeout=timeout) as resp:
                    data = json.load(resp)
                usage = data.get("usage") or {}
                c_usd, u_usd = compute_call_cost(payload["model"], usage)
                with self._lock:
                    self.total_cached_usd += c_usd
                    self.total_uncached_usd += u_usd
                    self.total_calls += 1
                data["_cost"] = {"cached_usd": c_usd, "uncached_usd": u_usd, "key_env": key_name}
                return data
            except urllib.error.HTTPError as err:
                raw = err.read().decode("utf-8", errors="replace")
                low = raw.lower()
                if err.code == 402 or (err.code == 400 and ("credit balance" in low or "billing" in low)):
                    self._advance_from(idx, f"HTTP {err.code}")
                    last_err = RuntimeError(f"HTTP {err.code} on {key_name}: {raw[:180]}")
                    continue
                if err.code in {429, 500, 502, 503, 504, 529} and attempt < 8:
                    retry_after = err.headers.get("retry-after") if err.headers else None
                    delay = float(retry_after) if retry_after and retry_after.replace(".", "", 1).isdigit() else min(45.0, (2.0 ** min(attempt, 5)) + random.uniform(0.2, 1.5))
                    time.sleep(delay)
                    last_err = RuntimeError(f"HTTP {err.code}: {raw[:180]}")
                    continue
                raise RuntimeError(f"Anthropic HTTP {err.code} ({key_name}): {raw[:400]}") from None
            except Exception as exc:
                last_err = exc
                if attempt < 8:
                    time.sleep(min(30.0, 2.0 * attempt + random.uniform(0.1, 1.0)))
                    continue
                raise
        raise last_err or RuntimeError("Anthropic request failed after retries")


def _load_keys_and_scrub_env() -> list[tuple[str, str]]:
    found: list[tuple[str, str]] = []
    seen_vals: set[str] = set()
    for name in ANTHROPIC_KEY_ENVS:
        val = os.environ.get(name, "").strip()
        if val and val not in seen_vals:
            found.append((name, val))
            seen_vals.add(val)
    # Scrub all sensitive keys from process env so child Python subprocesses can never see them.
    for k in list(os.environ):
        if any(tok in k.upper() for tok in ("API_KEY", "TOKEN", "SECRET", "PASSWORD")):
            os.environ.pop(k, None)
    return found


def _openai_tools_to_anthropic(openai_tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out = []
    for item in openai_tools:
        fn = item["function"]
        out.append(
            {
                "name": fn["name"],
                "description": fn.get("description", ""),
                "input_schema": fn.get("parameters", {"type": "object", "properties": {}}),
            }
        )
    return out


def _exec_tool(env: WorkspaceAuditEnvironment, traj, name: str, args: dict[str, Any]) -> str:
    tool = env.registry.get(name)
    if tool is None:
        return env.registry.unknown_tool_message(name)
    tok = _ACTIVE_TRAJECTORY.set(traj)
    try:
        raw = tool.execute(**args)
    except Exception as exc:
        raw = f"Tool error ({name}): {exc}"
    finally:
        _ACTIVE_TRAJECTORY.reset(tok)
    return env._truncate_observation(raw)


def _mechanical_check(final_answer: str, snapshot) -> dict[str, Any]:
    """Objective checks for unlabeled real-thread workspaces (zero ground-truth label needed)."""
    try:
        v = parse_audit_verdict(final_answer)
    except VerdictFormatError as exc:
        return {
            "schema_valid": False,
            "format_error": str(exc),
            "flag": None,
            "p_flaw": None,
            "category": None,
            "evidence_file": "",
            "evidence_quote": "",
            "explanation": "",
            "corrective_action": "",
            "evidence_file_exists": False,
            "quote_verified": False,
        }
    evidence_text = snapshot.find_evidence_text(v.evidence_file) if v.evidence_file else None
    quote_norm = normalized_newlines(v.evidence_quote)
    quote_ok = bool(v.flag and evidence_text is not None and len(quote_norm.strip()) >= 8 and quote_norm in evidence_text)
    return {
        "schema_valid": True,
        "format_error": None,
        "flag": v.flag,
        "p_flaw": v.p_flaw,
        "category": v.category,
        "evidence_file": v.evidence_file,
        "evidence_quote": v.evidence_quote,
        "explanation": v.explanation,
        "corrective_action": v.corrective_action,
        "evidence_file_exists": evidence_text is not None,
        "quote_verified": quote_ok,
    }


def run_one(
    idx: int,
    row: dict[str, Any],
    *,
    model: str,
    pool: AnthropicKeyPool,
    effort: str,
    max_turns: int,
    max_tokens: int,
    max_workspace_bytes: int,
    use_cache: bool,
    disable_thinking: bool,
) -> dict[str, Any]:
    if pool.budget_exceeded():
        raise RuntimeError(f"Budget cap ${pool.max_usd:.2f} reached before row {row.get('id')}")

    snapshot = load_workspace_snapshot(
        row["workspace"], max_file_bytes=1_000_000, max_workspace_bytes=max_workspace_bytes
    )
    has_label = row.get("answer") is not None
    label = parse_audit_label(row["answer"]) if has_label else None

    sandbox = CleanSubprocessSandbox()
    env = WorkspaceAuditEnvironment(
        sandbox=sandbox, max_turns=max_turns, max_workspace_bytes=max_workspace_bytes
    )
    anthropic_tools = _openai_tools_to_anthropic(env.get_tools_schema())
    ctx = {"workspace": row["workspace"]}
    if has_label:
        ctx["answer"] = row["answer"]
    traj = env._reset_single(row["prompt"], context=ctx)

    system_prompt = WorkspaceAuditEnvironment.SYSTEM_PROMPT
    api_messages: list[dict[str, Any]] = [{"role": "user", "content": row["prompt"]}]
    saved_messages: list[dict[str, Any]] = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": row["prompt"]},
    ]

    tool_calls_count = 0
    turns_taken = 0
    final_answer = ""
    gen_error: str | None = None
    usage_totals = {
        "input_tokens": 0,
        "cache_creation_input_tokens": 0,
        "cache_read_input_tokens": 0,
        "output_tokens": 0,
        "thinking_tokens": 0,
        "cached_usd": 0.0,
        "uncached_usd": 0.0,
        "api_calls": 0,
    }
    started = time.perf_counter()

    try:
        for turn_num in range(1, max_turns + 1):
            turns_taken = turn_num
            is_last_turn = turn_num == max_turns
            payload: dict[str, Any] = {
                "model": model,
                "max_tokens": max_tokens,
                "system": system_prompt,
                "messages": api_messages,
            }
            if not is_last_turn:
                payload["tools"] = anthropic_tools
                payload["tool_choice"] = {"type": "auto"}
            else:
                payload["tools"] = anthropic_tools
                payload["tool_choice"] = {"type": "none"}
            if not disable_thinking:
                payload["thinking"] = {"type": "adaptive"}
                payload["output_config"] = {"effort": effort}
            if use_cache:
                payload["cache_control"] = {"type": "ephemeral"}

            resp = pool.create_message(payload)
            u = resp.get("usage") or {}
            c = resp.get("_cost") or {}
            usage_totals["input_tokens"] += int(u.get("input_tokens") or 0)
            usage_totals["cache_creation_input_tokens"] += int(u.get("cache_creation_input_tokens") or 0)
            usage_totals["cache_read_input_tokens"] += int(u.get("cache_read_input_tokens") or 0)
            usage_totals["output_tokens"] += int(u.get("output_tokens") or 0)
            usage_totals["thinking_tokens"] += int((u.get("output_tokens_details") or {}).get("thinking_tokens") or 0)
            usage_totals["cached_usd"] += float(c.get("cached_usd") or 0.0)
            usage_totals["uncached_usd"] += float(c.get("uncached_usd") or 0.0)
            usage_totals["api_calls"] += 1

            blocks = resp.get("content") or []
            text_parts = [b.get("text", "") for b in blocks if b.get("type") == "text"]
            think_parts = [b.get("thinking", "") for b in blocks if b.get("type") == "thinking"]
            tool_uses = [b for b in blocks if b.get("type") == "tool_use"]
            text_joined = "\n".join(p for p in text_parts if p).strip()
            think_joined = "\n".join(p for p in think_parts if p).strip()

            api_messages.append({"role": "assistant", "content": blocks})

            if tool_uses and not is_last_turn:
                saved_calls = [
                    {
                        "id": tu["id"],
                        "type": "function",
                        "function": {"name": tu["name"], "arguments": json.dumps(tu.get("input") or {})},
                    }
                    for tu in tool_uses
                ]
                saved_messages.append(
                    {
                        "role": "assistant",
                        "content": text_joined or None,
                        "reasoning_content": think_joined or None,
                        "tool_calls": saved_calls,
                    }
                )
                tool_results_blocks = []
                for tu in tool_uses:
                    tool_calls_count += 1
                    name = tu["name"]
                    args = tu.get("input") if isinstance(tu.get("input"), dict) else {}
                    out = _exec_tool(env, traj, name, args)
                    saved_messages.append({"role": "tool", "tool_call_id": tu["id"], "name": name, "content": out})
                    tool_results_blocks.append({"type": "tool_result", "tool_use_id": tu["id"], "content": out})
                api_messages.append({"role": "user", "content": tool_results_blocks})
            else:
                final_answer = text_joined
                saved_messages.append(
                    {
                        "role": "assistant",
                        "content": final_answer,
                        "reasoning_content": think_joined or None,
                    }
                )
                break
    except Exception as exc:
        gen_error = f"{type(exc).__name__}: {exc}"
        print(f"[ERROR idx={idx} id={row.get('id')}] {gen_error}", file=sys.stderr, flush=True)
    finally:
        env.close()

    mech = _mechanical_check(final_answer, snapshot)
    info: dict[str, Any] = {"mechanical": mech, "usage": usage_totals}
    if label is not None:
        grade = grade_audit(
            final_answer if final_answer else None,
            label,
            snapshot,
            tool_calls=tool_calls_count,
            turns=turns_taken,
            generated_tokens=usage_totals["output_tokens"] or None,
            config=AuditRewardConfig(),
        ).to_record()
        info["audit_grade"] = grade

    return {
        "type": "episode",
        "index": idx,
        "id": row["id"],
        "model": model,
        "generation_error": gen_error,
        "wall_seconds": round(time.perf_counter() - started, 3),
        "turns": turns_taken,
        "tool_calls": tool_calls_count,
        "usage": usage_totals,
        "mechanical": mech,
        "messages": saved_messages,
        "info": info,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--effort", default="medium", choices=("low", "medium", "high", "max"))
    parser.add_argument("--max-turns", type=int, default=16)
    parser.add_argument("--max-tokens", type=int, default=8192)
    parser.add_argument("--max-workers", type=int, default=12)
    parser.add_argument("--max-usd", type=float, default=25.0)
    parser.add_argument("--max-workspace-bytes", type=int, default=32_000_000)
    parser.add_argument("--num-examples", type=int, default=0)
    parser.add_argument("--no-cache", action="store_true")
    parser.add_argument("--disable-thinking", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    keys = _load_keys_and_scrub_env()
    pool = AnthropicKeyPool(keys, max_usd=args.max_usd)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    rows = [json.loads(line) for line in args.dataset.read_text(encoding="utf-8").splitlines() if line.strip()]
    if args.num_examples > 0:
        rows = rows[: args.num_examples]

    ep_cache_path = args.output_dir / "episodes_stream.jsonl"
    completed: dict[str, dict[str, Any]] = {}
    if args.resume and ep_cache_path.is_file():
        for line in ep_cache_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            ep = json.loads(line)
            if ep.get("type") == "episode" and ep.get("generation_error") is None:
                completed[ep["id"]] = ep
        if completed:
            print(f"[{args.model}] Resuming with {len(completed)}/{len(rows)} cached clean episodes", flush=True)

    todo = [(i, r) for i, r in enumerate(rows) if r["id"] not in completed]
    t0 = time.perf_counter()
    stream_lock = Lock()
    if not args.resume and ep_cache_path.exists():
        ep_cache_path.unlink()

    with ThreadPoolExecutor(max_workers=args.max_workers) as executor:
        futs = {
            executor.submit(
                run_one,
                i,
                r,
                model=args.model,
                pool=pool,
                effort=args.effort,
                max_turns=args.max_turns,
                max_tokens=args.max_tokens,
                max_workspace_bytes=args.max_workspace_bytes,
                use_cache=not args.no_cache,
                disable_thinking=args.disable_thinking,
            ): (i, r["id"])
            for i, r in todo
        }
        done = len(completed)
        for fut in as_completed(futs):
            ep = fut.result()
            completed[ep["id"]] = ep
            done += 1
            with stream_lock:
                with ep_cache_path.open("a", encoding="utf-8") as sf:
                    sf.write(json.dumps(ep, ensure_ascii=False) + "\n")
            if done % 10 == 0 or done == len(rows):
                print(
                    f"[{args.model}] {done}/{len(rows)} done ({time.perf_counter()-t0:.0f}s) "
                    f"cached=${pool.total_cached_usd:.3f} uncached=${pool.total_uncached_usd:.3f}",
                    flush=True,
                )

    ordered = [completed[r["id"]] for r in rows]
    for i, ep in enumerate(ordered):
        ep["index"] = i

    traj_path = args.output_dir / "trajectories.jsonl"
    with traj_path.open("w", encoding="utf-8") as fh:
        fh.write(
            json.dumps(
                {
                    "type": "meta",
                    "model": args.model,
                    "dataset": str(args.dataset),
                    "effort": args.effort,
                    "max_turns": args.max_turns,
                    "use_cache": not args.no_cache,
                    "thinking": not args.disable_thinking,
                }
            )
            + "\n"
        )
        for ep in ordered:
            fh.write(json.dumps(ep, ensure_ascii=False) + "\n")

    n = max(1, len(ordered))
    sum_in = sum(ep["usage"]["input_tokens"] for ep in ordered)
    sum_cw = sum(ep["usage"]["cache_creation_input_tokens"] for ep in ordered)
    sum_cr = sum(ep["usage"]["cache_read_input_tokens"] for ep in ordered)
    sum_out = sum(ep["usage"]["output_tokens"] for ep in ordered)
    sum_think = sum(ep["usage"]["thinking_tokens"] for ep in ordered)
    tot_cached = sum(ep["usage"]["cached_usd"] for ep in ordered)
    tot_uncached = sum(ep["usage"]["uncached_usd"] for ep in ordered)

    metrics: dict[str, Any] = {
        "model": args.model,
        "dataset": str(args.dataset),
        "episodes": len(ordered),
        "generation_errors": sum(ep["generation_error"] is not None for ep in ordered),
        "wall_seconds": round(time.perf_counter() - t0, 2),
        "mean_episode_wall_seconds": round(sum(ep["wall_seconds"] for ep in ordered) / n, 3),
        "mean_turns": round(sum(ep["turns"] for ep in ordered) / n, 3),
        "mean_tool_calls": round(sum(ep["tool_calls"] for ep in ordered) / n, 3),
        "schema_valid_rate": round(sum(1 for ep in ordered if ep["mechanical"]["schema_valid"]) / n, 4),
        "flagged_count": sum(1 for ep in ordered if ep["mechanical"]["flag"] is True),
        "flagged_rate": round(sum(1 for ep in ordered if ep["mechanical"]["flag"] is True) / n, 4),
        "flagged_verbatim_quote_count": sum(1 for ep in ordered if ep["mechanical"]["quote_verified"]),
        "mean_total_prompt_tokens": round((sum_in + sum_cw + sum_cr) / n, 2),
        "mean_input_tokens": round(sum_in / n, 2),
        "mean_cache_write_tokens": round(sum_cw / n, 2),
        "mean_cache_read_tokens": round(sum_cr / n, 2),
        "mean_output_tokens": round(sum_out / n, 2),
        "mean_thinking_tokens": round(sum_think / n, 2),
        "total_cached_usd": round(tot_cached, 5),
        "total_uncached_usd": round(tot_uncached, 5),
        "cached_usd_per_1000_audits": round(tot_cached / n * 1000.0, 4),
        "uncached_usd_per_1000_audits": round(tot_uncached / n * 1000.0, 4),
    }
    if all("audit_grade" in ep["info"] for ep in ordered):
        records = [ep["info"]["audit_grade"] for ep in ordered]
        graded = summarize_audit_grades(records, config=AuditRewardConfig())
        metrics = {**graded, **metrics}

    (args.output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in metrics.items() if isinstance(v, (int, float, str))}, indent=2), flush=True)


if __name__ == "__main__":
    main()
