#!/usr/bin/env python
"""Score a model on a workspace-audit eval set with one command: the base model, an SFT or GRPO LoRA, or any
OpenAI-compatible endpoint. Each seed runs the exact ``workspace_audit`` environment through Halo's own eval loop
(``scripts/environments/inference/eval_env.py``), saves the full trajectories, and reports the audit metrics of
``halo.environments.tasks.audit.metrics`` plus tokens and request latency. Several seeds give the mean and the
standard deviation of each metric.

    # A running server (vLLM, SGLang, OpenRouter, ...)
    python competition/eval/eval_audit.py --dataset eval.jsonl --model gemma-4-e4b \
        --base_url http://localhost:8000/v1 --seeds 0 1 2 --output_dir /outputs/eval/base

    # Start a local vLLM server first (needs vllm on PATH), with an optional LoRA adapter
    python competition/eval/eval_audit.py --dataset eval.jsonl --serve google/gemma-4-E4B-it \
        --adapter /outputs/sft-e4b/run/checkpoint-200 --seeds 0 1 2 --output_dir /outputs/eval/sft

    # Thinking on at a reasoning effort: the server takes the effort template and the Gemma 4 reasoning parser
    python competition/eval/eval_audit.py --dataset eval.jsonl --serve google/gemma-4-26B-A4B-it \
        --reasoning_effort high --save_reasoning --seeds 0 1 2 --output_dir /outputs/eval/26b-high

The dataset holds ``prompt``, ``answer`` (the audit label) and ``workspace`` columns (agent-docs/training-methods/
async-grpo/environments/tasks/workspace-audit.md). ``--training_config`` grades under a training run's contract, as
``eval_env.py`` does. The sandbox of ``run_python_readonly`` defaults to ``local``, because bubblewrap cannot create
namespaces inside a HuggingFace Job; on that backend a model's program can read the process environment, so run the
eval with no secret in it.

``--reasoning_effort`` sets the environment's level, which each request states and the effort template renders;
``--thinking`` sends ``enable_thinking: true`` for a template that thinks only when asked (the E4B stock one). Either
one makes ``--reasoning_parser`` default to ``gemma4`` and ``--max_tokens`` to 8192, and ``--reasoning_effort`` with
``--serve`` makes ``--chat_template`` default to the Gemma 4 effort template.

Every row of the dataset counts in every metric: an episode that ended with no grade (a generation error), or a row
with no episode, scores as a failed verdict on its label, and ``ungraded_episodes`` counts them.

Writes, under ``--output_dir``: ``seed<N>/trajectories.jsonl``, ``seed<N>/results.json``, ``seed<N>/metrics.json`` and
``summary.json`` (every seed, and the mean and standard deviation over seeds).
"""

import argparse
import dataclasses
import json
import math
import os
import statistics
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

import httpx
from openai import AsyncOpenAI

from halo.entrypoints import eval_contract, generic_env_eval
from halo.environments.episodes.episode_keys import ANSWER_KEY
from halo.environments.rollout_config import ENABLE_THINKING, VALID_REASONING_EFFORTS
from halo.environments.tasks.audit.grading import AuditRewardConfig, grade_audit
from halo.environments.tasks.audit.metrics import summarize_audit_grades
from halo.environments.tasks.audit.snapshot import WorkspaceSnapshot
from halo.environments.tasks.audit.verdict import parse_audit_label
from halo.environments.tasks.audit.workspace_audit import AUDIT_GRADE_KEY
from halo.inference.openai_client import build_openai_client
from scripts.environments.inference import eval_env

EFFORT_TEMPLATE = "jinja-templates/gemma4/gemma4-reasoning-effort.jinja"
# Per-turn token cap when the model thinks, so a turn's reasoning is not cut before its tool call or verdict.
THINKING_MAX_TOKENS = 8192
# Printed first, in this order: the score beside the constant always-clean baseline, then detection and grounding.
HEADLINE_METRICS = (
    "mean_score",
    "constant_always_clean_score",
    "constant_best_clean_score",
    "accuracy",
    "constant_always_clean_accuracy",
    "balanced_accuracy",
    "p_flaw_auroc",
    "recall",
    "false_positive_rate",
    "flawed_solve_rate",
    "localized_flaw_recall",
    "schema_valid_rate",
    "ungraded_episodes",
)


class TimedTransport(httpx.AsyncHTTPTransport):
    """Records the seconds each request takes until its response headers arrive. A non-streaming chat completion
    sends its headers after the whole reply is generated, so this is the generation latency the auditor adds."""

    def __init__(self, latencies: list[float], **kwargs) -> None:
        super().__init__(**kwargs)
        self.latencies = latencies

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        started = time.perf_counter()
        response = await super().handle_async_request(request)
        self.latencies.append(time.perf_counter() - started)
        return response


def timed_client_factory(latencies: list[float]):
    """A drop-in for ``build_openai_client`` whose client times every request through :class:`TimedTransport`."""

    def build(base_url: str | None = None, api_key_override: str | None = None) -> AsyncOpenAI:
        reference = build_openai_client(base_url=base_url, api_key_override=api_key_override)
        return AsyncOpenAI(
            base_url=reference.base_url,
            api_key=reference.api_key,
            max_retries=reference.max_retries,
            http_client=httpx.AsyncClient(transport=TimedTransport(latencies), timeout=None),
        )

    return build


def eval_env_args(argv: list[str]) -> argparse.Namespace:
    """eval_env.py's own parser over ``argv``, so every flag and default is the script's."""
    saved = sys.argv
    sys.argv = ["eval_env.py", *argv]
    try:
        return eval_env.parse_args()
    finally:
        sys.argv = saved


def with_rollout_overrides(
    build_rollout,
    template_kwargs: dict[str, Any],
    *,
    top_k: int | None = None,
    min_p: float | None = None,
):
    """``rollout_config_from_args`` with ``template_kwargs`` and optional sampler cuts (``top_k``, ``min_p``)
    laid over the rollout config eval_env.py builds."""

    def build(*args, **kwargs):
        rollout = build_rollout(*args, **kwargs)
        updates: dict[str, Any] = {"chat_template_kwargs": {**rollout.chat_template_kwargs, **template_kwargs}}
        if top_k is not None:
            updates["top_k"] = top_k
        if min_p is not None:
            updates["min_p"] = min_p
        return dataclasses.replace(rollout, **updates)

    return build


def failed_grade(answer: Any, reason: str) -> dict[str, Any]:
    """The grade record of a row whose episode carries none: a missing verdict on the row's label, which scores 0."""
    grade = grade_audit(
        None,
        parse_audit_label(answer),
        WorkspaceSnapshot(files={}),
        tool_calls=0,
        turns=0,
        generated_tokens=None,
        config=AuditRewardConfig(),
    )
    return dataclasses.replace(grade, format_error=reason).to_record()


def read_seed_records(trajectories: Path, answers: list[Any]) -> tuple[list[dict[str, Any]], int, dict[str, Any]]:
    """One grade record per dataset row, in row order (an episode's ``index``), the count of rows that carried no grade,
    and the reward knobs the episodes were graded under (the meta line's ``env_kwargs``)."""
    grades: dict[int, dict | None] = {}
    errors: dict[int, str | None] = {}
    knobs: dict[str, Any] = {}
    for line in trajectories.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        if row.get("type") == "meta":
            knobs = (row.get("env_kwargs") or {}).get("audit_reward") or {}
        elif row.get("type") == "episode":
            grades[row["index"]] = (row.get("info") or {}).get(AUDIT_GRADE_KEY)
            errors[row["index"]] = row.get("generation_error")
    records, ungraded = [], 0
    for index, answer in enumerate(answers):
        grade = grades.get(index)
        if grade is None:
            ungraded += 1
            cause = errors.get(index) if index in grades else "the row has no episode in the trajectory file"
            grade = failed_grade(answer, f"ungraded episode: {cause or 'no grade recorded'}")
        records.append(grade)
    return records, ungraded, knobs


def percentile(values: list[float], fraction: float) -> float:
    if not values:
        return math.nan
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(fraction * len(ordered)))]


def episode_telemetry(trajectories: Path) -> dict[str, float]:
    """Token and turn telemetry of the saved episodes (each episode's ``info.eval_stats``)."""
    stats, errors = [], 0
    for line in trajectories.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        if row.get("type") != "episode":
            continue
        errors += row.get("generation_error") is not None
        stats.append((row.get("info") or {}).get("eval_stats") or {})
    count = len(stats)
    return {
        "mean_completion_tokens": statistics.fmean(s.get("completion_tokens", 0) for s in stats)
        if count
        else math.nan,
        "mean_generations": statistics.fmean(s.get("generations", 0) for s in stats) if count else math.nan,
        "length_capped_rate": sum(bool(s.get("length_capped")) for s in stats) / count if count else math.nan,
        "generation_errors": float(errors),
    }


def run_seed(seed: int, options: argparse.Namespace, base_url: str, model: str, seed_dir: Path) -> dict[str, float]:
    seed_dir.mkdir(parents=True, exist_ok=True)
    trajectories = seed_dir / "trajectories.jsonl"
    user_env_kwargs = json.loads(options.env_kwargs)
    env_kwargs = {
        "sandbox_backend": options.sandbox_backend,
        **user_env_kwargs,
        **flag_env_kwargs(options),
    }
    if options.sandbox_backend == "local" and "sandbox_options" not in user_env_kwargs:
        # Clear remote/modal sandbox options from a training config when evaluating on the local backend.
        env_kwargs["sandbox_options"] = {}
    argv = [
        "--env_type",
        "workspace_audit",
        "--dataset",
        options.dataset,
        "--split",
        options.split,
        "--context_fields",
        "workspace",
        "--base_url",
        base_url,
        "--model",
        model,
        "--seed",
        str(seed),
        "--num_examples",
        str(options.num_examples),
        "--max_workers",
        str(options.max_workers),
        "--env_kwargs",
        json.dumps(env_kwargs),
        "--save_trajectories",
        str(trajectories),
        "--output_path",
        str(seed_dir / "results.json"),
    ]
    optional = {
        "--api_key": options.api_key,
        "--training_config": options.training_config,
        "--temperature": options.temperature,
        "--top_p": options.top_p,
        "--max_tokens": options.max_tokens,
        "--max_turns": options.max_turns,
    }
    argv += [item for flag, value in optional.items() if value is not None for item in (flag, str(value))]
    if options.save_reasoning:
        argv.append("--save_reasoning")

    latencies: list[float] = []
    generic_env_eval.build_openai_client = timed_client_factory(latencies)
    eval_args = eval_env_args(argv)
    started = time.perf_counter()
    generic_env_eval.run_generic_env_eval(eval_args)
    wall = time.perf_counter() - started

    answers = [example["context"].get(ANSWER_KEY) for example in generic_env_eval.build_column_examples(eval_args)]
    records, ungraded, knobs = read_seed_records(trajectories, answers)
    metrics = {
        **summarize_audit_grades(records, config=AuditRewardConfig(**knobs)),
        "ungraded_episodes": float(ungraded),
        **episode_telemetry(trajectories),
        "requests": float(len(latencies)),
        "mean_request_latency_s": statistics.fmean(latencies) if latencies else math.nan,
        "p50_request_latency_s": percentile(latencies, 0.5),
        "p95_request_latency_s": percentile(latencies, 0.95),
        "wall_seconds": wall,
    }
    (seed_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


def flag_env_kwargs(options: argparse.Namespace) -> dict[str, Any]:
    """The environment options this script's flags own."""
    owned = {
        "reasoning_effort": options.reasoning_effort,
        "carry_reasoning": (options.carry_reasoning or options.carry_all_reasoning) or None,
        "carry_all_reasoning": options.carry_all_reasoning or None,
    }
    return {key: value for key, value in owned.items() if value is not None}


def aggregate(per_seed: dict[int, dict[str, float]]) -> dict[str, dict[str, float]]:
    """The mean and the sample standard deviation over seeds of each metric (NaN seeds left out)."""
    summary = {}
    for name in next(iter(per_seed.values())):
        values = [metrics[name] for metrics in per_seed.values() if not math.isnan(metrics[name])]
        summary[name] = {
            "mean": statistics.fmean(values) if values else math.nan,
            "std": statistics.stdev(values) if len(values) > 1 else math.nan,
            "seeds": float(len(values)),
        }
    return summary


def wait_for_server(base_url: str, process: subprocess.Popen, timeout: float) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        if process.poll() is not None:
            raise SystemExit(f"the vLLM server exited with code {process.returncode} before it was ready")
        try:
            with urllib.request.urlopen(f"{base_url}/models", timeout=5) as response:
                if response.status == 200:
                    return
        except OSError:
            time.sleep(5)
    raise SystemExit(f"the vLLM server was not ready after {timeout:.0f} s")


def start_server(options: argparse.Namespace) -> tuple[subprocess.Popen, str, str]:
    """A local vLLM server of ``--serve``, with the Gemma 4 tool parser and, given ``--adapter``, the LoRA under the
    served name. Returns the process, its base URL and the model name requests use."""
    name = options.model or "audit-model"
    command = [
        "vllm",
        "serve",
        options.serve,
        "--port",
        str(options.port),
        "--enable-auto-tool-choice",
        "--tool-call-parser",
        options.tool_call_parser,
        "--seed",
        "0",
    ]
    if options.adapter:
        command += [
            "--enable-lora",
            "--max-lora-rank",
            str(options.max_lora_rank),
            "--lora-modules",
            f"{name}={options.adapter}",
        ]
    else:
        command += ["--served-model-name", name]
    command += options.vllm_arg
    if options.chat_template:
        command += ["--chat-template", options.chat_template]
    if options.reasoning_parser:
        command += ["--reasoning-parser", options.reasoning_parser]
    if (options.reasoning_parser or getattr(options, "training_config", None)) and (
        "--return-tokens-as-token-ids" not in command
    ):
        command.append("--return-tokens-as-token-ids")
    print("[eval_audit] " + " ".join(command), flush=True)  # noqa: T201
    process = subprocess.Popen(command)
    base_url = f"http://localhost:{options.port}/v1"
    wait_for_server(base_url, process, options.server_timeout)
    return process, base_url, name


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", required=True, help="Eval data: a local file, a save_to_disk dir or a Hub id.")
    parser.add_argument("--split", default="train", help="Dataset split (a local JSONL file has only 'train').")
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0], help="One eval run per seed (judging: 0 1 2).")
    parser.add_argument("--model", default=None, help="Served model name (required with --base_url).")
    parser.add_argument("--base_url", default=None, help="OpenAI-compatible endpoint of a running server.")
    parser.add_argument("--api_key", default=None, help="Endpoint key (default: eval_env.py's own resolution).")
    parser.add_argument("--serve", default=None, help="Start a local vLLM server of this base model instead.")
    parser.add_argument("--adapter", default=None, help="LoRA adapter directory served on top of --serve.")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--tool_call_parser", default="gemma4")
    parser.add_argument("--max_lora_rank", type=int, default=64)
    parser.add_argument("--vllm_arg", action="append", default=[], help="Extra vllm serve argument (repeatable).")
    parser.add_argument("--server_timeout", type=float, default=1200.0)
    parser.add_argument("--training_config", default=None, help="Grade under this training YAML's contract.")
    parser.add_argument("--num_examples", type=int, default=0, help="Cap on rows (0 = all).")
    parser.add_argument("--max_workers", type=int, default=16)
    parser.add_argument("--temperature", type=float, default=None)
    parser.add_argument("--top_p", type=float, default=None)
    parser.add_argument("--top_k", type=int, default=None)
    parser.add_argument("--min_p", type=float, default=None)
    parser.add_argument("--max_tokens", type=int, default=None)
    parser.add_argument("--max_turns", type=int, default=None)
    parser.add_argument("--sandbox_backend", default="local")
    parser.add_argument("--env_kwargs", default="{}", help="JSON merged into the environment config.")
    parser.add_argument(
        "--reasoning_effort",
        choices=VALID_REASONING_EFFORTS,
        default=None,
        help="The environment's reasoning effort, stated in every request (default: none).",
    )
    parser.add_argument(
        "--thinking", action="store_true", help="Send enable_thinking: true with every request's template variables."
    )
    parser.add_argument(
        "--carry_reasoning",
        action="store_true",
        help="Send the last assistant turn's reasoning back in the next request; the served template must render it.",
    )
    parser.add_argument(
        "--carry_all_reasoning",
        action="store_true",
        help="Keep every prior assistant turn's reasoning in the prompt for full KV prefix reuse and working memory.",
    )
    parser.add_argument(
        "--save_reasoning", action="store_true", help="Keep each turn's reasoning in the trajectory files."
    )
    parser.add_argument(
        "--chat_template",
        default=None,
        help=f"Chat template file for --serve (default with --reasoning_effort: {EFFORT_TEMPLATE}).",
    )
    parser.add_argument(
        "--reasoning_parser",
        default=None,
        help="vLLM reasoning parser for --serve (default with --thinking or --reasoning_effort: gemma4).",
    )
    options = parser.parse_args()
    if (options.base_url is None) == (options.serve is None):
        raise SystemExit("pass exactly one of --base_url and --serve")
    if options.base_url is not None and options.model is None:
        raise SystemExit("--base_url needs --model")
    owned = sorted(set(json.loads(options.env_kwargs)) & {"reasoning_effort", "carry_reasoning", "carry_all_reasoning"})
    if owned:
        raise SystemExit(f"set {owned} with their flags, not --env_kwargs, which would override them")
    contract = eval_contract.load_training_contract(options.training_config) if options.training_config else None
    contract_thinks = bool(contract is not None and contract.async_config.rollout_thinking)
    thinks = options.thinking or options.reasoning_effort is not None or contract_thinks
    if thinks:
        options.reasoning_parser = options.reasoning_parser or "gemma4"
        if contract is None:
            options.max_tokens = options.max_tokens or THINKING_MAX_TOKENS
    if options.serve is not None:
        if contract is not None and contract.model_config.chat_template:
            options.chat_template = options.chat_template or contract.model_config.chat_template
        elif options.reasoning_effort is not None:
            options.chat_template = options.chat_template or EFFORT_TEMPLATE
    template_kwargs = {ENABLE_THINKING: True} if options.thinking else {}
    generic_env_eval.rollout_config_from_args = with_rollout_overrides(
        eval_contract.rollout_config_from_args,
        template_kwargs,
        top_k=options.top_k,
        min_p=options.min_p,
    )

    output_dir = Path(options.output_dir)
    server = None
    if options.serve is not None:
        server, base_url, model = start_server(options)
    else:
        base_url, model = options.base_url, options.model
    try:
        per_seed = {
            seed: run_seed(seed, options, base_url, model, output_dir / f"seed{seed}") for seed in options.seeds
        }
    finally:
        if server is not None:
            server.terminate()
            server.wait(timeout=60)
    summary = {
        "model": model,
        "serve": options.serve,
        "adapter": options.adapter,
        "dataset": options.dataset,
        "seeds": options.seeds,
        "reasoning_effort": options.reasoning_effort,
        "thinking": thinks,
        "temperature": options.temperature,
        "top_p": options.top_p,
        "top_k": options.top_k,
        "min_p": options.min_p,
        "carry_reasoning": bool(options.carry_reasoning or options.carry_all_reasoning),
        "carry_all_reasoning": bool(options.carry_all_reasoning),
        "max_tokens": options.max_tokens,
        "per_seed": per_seed,
        "aggregate": aggregate(per_seed),
        "overlay": json.loads(Path(".halo-overlay.json").read_text())
        if os.path.isfile(".halo-overlay.json")
        else None,
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    lines = {
        name: f"{name:30s} {value['mean']:.4f} ± {value['std']:.4f}  (seeds: {value['seeds']:.0f})"
        for name, value in summary["aggregate"].items()
    }
    print("\n".join(lines[name] for name in HEADLINE_METRICS if name in lines) + "\n")  # noqa: T201
    print("\n".join(line for name, line in lines.items() if name not in HEADLINE_METRICS))  # noqa: T201


if __name__ == "__main__":
    main()
