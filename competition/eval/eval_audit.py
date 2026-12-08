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

The dataset holds ``prompt``, ``answer`` (the audit label) and ``workspace`` columns (agent-docs/training-methods/
async-grpo/environments/tasks/workspace-audit.md). ``--training_config`` grades under a training run's contract, as
``eval_env.py`` does. The sandbox of ``run_python_readonly`` defaults to ``local``, because bubblewrap cannot create
namespaces inside a HuggingFace Job; on that backend a model's program can read the process environment, so run the
eval with no secret in it.

Writes, under ``--output_dir``: ``seed<N>/trajectories.jsonl``, ``seed<N>/results.json``, ``seed<N>/metrics.json`` and
``summary.json`` (every seed, and the mean and standard deviation over seeds).
"""

import argparse
import json
import math
import os
import statistics
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import httpx
from openai import AsyncOpenAI

from halo.entrypoints import generic_env_eval
from halo.environments.tasks.audit.metrics import summarize_audit_grades
from halo.inference.openai_client import build_openai_client
from scripts.environments.inference import eval_env
from scripts.environments.inference.report_audit_metrics import read_grade_records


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
    env_kwargs = {"sandbox_backend": options.sandbox_backend, **json.loads(options.env_kwargs)}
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
        "--max_tokens": options.max_tokens,
        "--max_turns": options.max_turns,
    }
    argv += [item for flag, value in optional.items() if value is not None for item in (flag, str(value))]

    latencies: list[float] = []
    generic_env_eval.build_openai_client = timed_client_factory(latencies)
    started = time.perf_counter()
    generic_env_eval.run_generic_env_eval(eval_env_args(argv))
    wall = time.perf_counter() - started

    records, ungraded = read_grade_records(str(trajectories))
    metrics = {
        **summarize_audit_grades(records),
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
    parser.add_argument("--max_tokens", type=int, default=None)
    parser.add_argument("--max_turns", type=int, default=None)
    parser.add_argument("--sandbox_backend", default="local")
    parser.add_argument("--env_kwargs", default="{}", help="JSON merged into the environment config.")
    options = parser.parse_args()
    if (options.base_url is None) == (options.serve is None):
        raise SystemExit("pass exactly one of --base_url and --serve")
    if options.base_url is not None and options.model is None:
        raise SystemExit("--base_url needs --model")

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
        "per_seed": per_seed,
        "aggregate": aggregate(per_seed),
        "overlay": json.loads(Path(".halo-overlay.json").read_text())
        if os.path.isfile(".halo-overlay.json")
        else None,
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    for name, value in summary["aggregate"].items():
        print(f"{name:28s} {value['mean']:.4f} ± {value['std']:.4f}  (seeds: {value['seeds']:.0f})")  # noqa: T201


if __name__ == "__main__":
    main()
