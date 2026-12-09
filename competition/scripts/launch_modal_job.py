#!/usr/bin/env python
# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["modal[api-proxy-support]>=1.0", "huggingface_hub>=1.8.0", "pyyaml>=6"]
# ///
"""Launch a Halo job of this checkout on Modal, after Halo 1.3.0's Modal recipe (human-docs/modal.md on the
docs/modal-online-grpo-competition branch): one container, Halo's release images, and a Modal Volume v2
(`halo-runs`) at /mnt/halo for data, caches and checkpoints.

The image is the Halo trainer image of the GPU (blackwell-1.3.0 for B200, hopper-1.3.0 for H100 and H200) plus the
vLLM 0.32.0 image's packages in /opt/vllm-env behind a `vllm` wrapper, as the recipe builds it for online GRPO. Its
own Halo sits at /workspace; the job replaces the code folders there with this checkout's (the overlay
launch_hf_job.py builds), so `halo launch` and every import run this checkout's code.

    # SFT of 26B-A4B on one B200, rows uploaded first: modal volume put halo-runs sft.jsonl /data/sft.jsonl
    uv run competition/scripts/launch_modal_job.py sft --config competition/configs/gemma4-26b-a4b-audit-sft-lora.yaml \
        --set 'dataset=["/mnt/halo/data/sft.jsonl"]' --timeout_hours 6
    # Merge the adapter into the base for the GRPO run (point to the final checkpoint-<N> directory)
    uv run competition/scripts/launch_modal_job.py exec --gpu B200 -- \
        python scripts/after_training/merge_peft_adapters.py --adapter_dir /mnt/halo/phase2/gemma4-26b-a4b-audit-sft-lora/checkpoint-144 \
        --output_dir /mnt/halo/phase2/gemma4-26b-a4b-audit-sft-merged
    # Live environmental GRPO on B200:4: two vLLM servers on GPUs 0-1, the trainer on GPUs 2-3
    uv run competition/scripts/launch_modal_job.py grpo \
        --config competition/configs/gemma4-26b-a4b-audit-env-grpo-whitecircle-lora.yaml --gpu B200:4 \
        --set 'dataset=["/mnt/halo/data/rl.jsonl"]' --whitecircle_environment_id <id> --whitecircle_policy_ids <4 ids>
    # An eval with a local vLLM server
    uv run competition/scripts/launch_modal_job.py exec --gpu B200 -- python competition/eval/eval_audit.py \
        --serve /mnt/halo/phase2/gemma4-26b-a4b-audit-sft-merged --dataset /mnt/halo/data/eval.jsonl \
        --reasoning_effort high --output_dir /mnt/halo/eval/sft

The config is resolved here (`--set`, the White Circle ids, `--sandbox_backend`) and sent as text, since
`dataset` cannot be set on Halo's command line; a launch refuses a config that still holds a `your_` placeholder.
A GRPO job starts one server per `rollout_server_configs` entry, each on its own GPU, and gives the trainer the rest.
Everything after a standalone `--` is passed on: Halo command-line overrides, or the command of `exec`.

Secrets are Modal secrets, referenced by name and never read here: `huggingface-secret` (HF_TOKEN) always,
`wandb-secret` with `--report_to wandb`, and `whitecircle-secret` (WHITECIRCLE_API_KEY) when the config scores a White
Circle term. `--dry_run` prints the job spec and imports nothing of Modal.
"""

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
# Run as a file (uv run), the script's own folder leads sys.path; the overlay code is imported from the checkout root.
sys.path.insert(0, str(REPO_ROOT))

from competition.scripts.launch_hf_job import OVERLAY_DIRS, build_overlay  # noqa: E402

VLLM_IMAGE = "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0"
TRAINER_IMAGES = {
    "B200": "public.ecr.aws/whitecircle/halo:blackwell-1.3.0",
    "H200": "public.ecr.aws/whitecircle/halo:hopper-1.3.0",
    "H100": "public.ecr.aws/whitecircle/halo:hopper-1.3.0",
}
VLLM_SITE = "/opt/vllm-env/lib/python3.12/site-packages"
VOLUME_NAME = "halo-runs"
MOUNT_PATH = "/mnt/halo"
CONFIG_PATH = "/tmp/halo-job/config.yaml"
OVERLAY_PATH = "/tmp/halo-overlay.tar.gz"
EFFORT_TEMPLATE = "/workspace/jinja-templates/gemma4/gemma4-reasoning-effort.jinja"
METHODS = {"sft": "sft", "grpo": "grpo/environmental", "exec": None}
DEFAULT_GPUS = {"sft": "B200", "grpo": "B200:4", "exec": "B200"}
PLACEHOLDER_PREFIXES = ("your_", "your-org/")
# The flags of each rollout server, from the GRPO configs' serving notes and the recipe's online GRPO server.
SERVER_FLAGS = [
    "--gpu-memory-utilization",
    "0.85",
    "--weight-transfer-config",
    '{"backend": "nccl"}',
    "--return-tokens-as-token-ids",
    "--logprobs-mode",
    "processed_logprobs",
    "--enable-prefix-caching",
    "--moe-backend",
    "triton",
    "--enable-auto-tool-choice",
    "--tool-call-parser",
    "gemma4",
    "--max-model-len",
    "49152",
]
JOB_ENV = {
    "PYTHONPATH": "/workspace",
    "PYTHONUNBUFFERED": "1",
    "CUDA_DEVICE_MAX_CONNECTIONS": "1",
    "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
    "HF_HOME": f"{MOUNT_PATH}/hf",
    "HF_DATASETS_CACHE": f"{MOUNT_PATH}/hf/datasets",
    "TMPDIR": "/tmp",
    "RAY_TMPDIR": "/tmp/ray",
    "HALO_DATA_ROOT": MOUNT_PATH,
}


def parse_gpu(gpu: str) -> tuple[str, int]:
    """The GPU type and count of a Modal `gpu=` string such as `B200:4`."""
    kind, _, count = gpu.partition(":")
    if kind not in TRAINER_IMAGES:
        raise SystemExit(f"--gpu {gpu}: Halo runs here on {sorted(TRAINER_IMAGES)}, with an optional :count")
    return kind, int(count or 1)


def whitecircle_terms(config: dict[str, Any]) -> list[dict[str, Any]]:
    return [term for term in config.get("rewards") or [] if term.get("source") == "whitecircle"]


def find_placeholders(value: Any, path: str = "") -> list[str]:
    """The paths of every string in the config that still holds a `your_` or `your-org/` placeholder."""
    if isinstance(value, dict):
        return [found for key, item in value.items() for found in find_placeholders(item, f"{path}.{key}".strip("."))]
    if isinstance(value, list):
        return [found for index, item in enumerate(value) for found in find_placeholders(item, f"{path}[{index}]")]
    return [path] if isinstance(value, str) and value.startswith(PLACEHOLDER_PREFIXES) else []


def resolve_config(options: argparse.Namespace) -> dict[str, Any]:
    """The config file with the launcher's overrides laid over it."""
    config = yaml.safe_load((REPO_ROOT / options.config).read_text(encoding="utf-8"))
    for item in options.set:
        key, separator, value = item.partition("=")
        if not separator:
            raise SystemExit(f"--set {item!r}: write KEY=VALUE, the value in YAML")
        config[key] = yaml.safe_load(value)
    terms = whitecircle_terms(config)
    if (options.whitecircle_environment_id or options.whitecircle_policy_ids) and not terms:
        raise SystemExit("the White Circle ids were given, but the config scores no whitecircle term")
    for term in terms:
        if options.whitecircle_environment_id:
            term["environment_id"] = options.whitecircle_environment_id
        if options.whitecircle_policy_ids:
            term["policies"] = list(options.whitecircle_policy_ids)
    if options.sandbox_backend:
        env_kwargs = config.setdefault("environment_kwargs", {})
        env_kwargs["sandbox_backend"] = options.sandbox_backend
        if options.sandbox_backend != "modal":
            env_kwargs.pop("sandbox_options", None)
    return config


def server_specs(config: dict[str, Any]) -> list[dict[str, Any]]:
    """One vLLM server per `rollout_server_configs` entry, on GPU 0, 1, ... in order, serving the config's model."""
    specs = []
    template = config.get("chat_template") or EFFORT_TEMPLATE
    if not template.startswith("/"):
        template = f"/workspace/{template}"
    thinking = config.get("rollout_thinking", True) is not False
    extra_flags = ["--reasoning-parser", "gemma4"] if thinking else []
    extra_flags += ["--chat-template", template]
    for gpu, server in enumerate(config.get("rollout_server_configs") or []):
        port = urlparse(server["url"]).port
        if port is None:
            raise SystemExit(f"rollout server url {server['url']!r} names no port")
        command = ["vllm", "serve", config["model_name_or_path"], "--port", str(port), *SERVER_FLAGS, *extra_flags]
        specs.append({"command": command, "env": {"CUDA_VISIBLE_DEVICES": str(gpu)}, "port": port})
    return specs


def build_job_spec(options: argparse.Namespace, args: list[str]) -> dict[str, Any]:
    """Everything the container runs, in plain data: the resolved config, the servers, the command and its GPUs."""
    kind, count = parse_gpu(options.gpu or DEFAULT_GPUS[options.job])
    config = resolve_config(options) if options.job != "exec" else None
    servers = server_specs(config) if options.job == "grpo" else []
    env = dict(JOB_ENV)
    if options.job == "exec":
        if not args:
            raise SystemExit("exec needs a command after --")
        command = list(args)
    else:
        train_gpus = count - len(servers)
        if train_gpus < 1:
            raise SystemExit(f"--gpu {options.gpu}: {len(servers)} servers leave no GPU for the trainer")
        output_dir = options.output_dir or f"{MOUNT_PATH}/phase2/{Path(options.config).stem}"
        overrides = [f"--output_dir={output_dir}", f"--report_to={options.report_to}", *args]
        command = ["halo", "launch", METHODS[options.job], CONFIG_PATH, "-n", str(train_gpus), "--", *overrides]
        env["CUDA_VISIBLE_DEVICES"] = ",".join(str(gpu) for gpu in range(len(servers), count))
        if servers:
            env["DIST_NCCL_TIMEOUT_MINUTES"] = "60"
    secrets = ["huggingface-secret"]
    if options.report_to == "wandb":
        secrets.append("wandb-secret")
    if config is not None and whitecircle_terms(config):
        secrets.append("whitecircle-secret")
    if options.attach_modal_secret or (
        config is not None and (config.get("environment_kwargs") or {}).get("sandbox_backend") == "modal"
    ):
        secrets.append("modal-secret")
    return {
        "job": options.job,
        "app": f"halo-{options.job}",
        "gpu": f"{kind}:{count}" if count > 1 else kind,
        "trainer_image": TRAINER_IMAGES[kind],
        "vllm_image": VLLM_IMAGE,
        "volume": f"{VOLUME_NAME} -> {MOUNT_PATH}",
        "timeout_hours": options.timeout_hours,
        "memory_gb": options.memory_gb,
        "secrets": secrets,
        "env": env,
        "servers": servers,
        "command": command,
        "config_path": CONFIG_PATH if config is not None else None,
        "config_text": yaml.safe_dump(config, sort_keys=False) if config is not None else None,
        "placeholders": find_placeholders(config) if config is not None else [],
    }


def run_job(spec: dict[str, Any]) -> int:
    """The container side: write the config, start the servers and wait for each, run the command, stop the servers
    and commit the Volume on every path. Standard library and Modal only, as it runs serialized in the image."""
    import modal  # noqa: PLC0415 - Modal's client exists where the job runs; a dry run needs none

    for folder in ("hf/datasets", "tmp", "phase2"):
        Path(MOUNT_PATH, folder).mkdir(parents=True, exist_ok=True)
    if spec["config_text"] is not None:
        Path(spec["config_path"]).parent.mkdir(parents=True, exist_ok=True)
        Path(spec["config_path"]).write_text(spec["config_text"], encoding="utf-8")
    processes = []
    try:
        for server in spec["servers"]:
            # cwd=/ and the wrapper's PYTHONSAFEPATH keep the trainer's /workspace off vLLM's import path.
            processes.append(subprocess.Popen(server["command"], env={**os.environ, **server["env"]}, cwd="/"))
        for server, process in zip(spec["servers"], processes, strict=True):
            deadline = time.time() + 1800
            while True:
                if process.poll() is not None:
                    raise RuntimeError(f"the vLLM server on port {server['port']} exited before it was ready")
                if time.time() > deadline:
                    raise RuntimeError(f"the vLLM server on port {server['port']} was not ready after 30 min")
                try:
                    urllib.request.urlopen(f"http://localhost:{server['port']}/health", timeout=5)
                    break
                except OSError:
                    time.sleep(5)
        return subprocess.run(spec["command"], env={**os.environ, **spec["env"]}, cwd="/workspace").returncode
    finally:
        for process in processes:
            process.terminate()
            try:
                process.wait(timeout=120)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=30)
        modal.Volume.from_name(VOLUME_NAME, version=2).commit()


def launch(spec: dict[str, Any], overlay: bytes, overlay_meta: dict[str, Any], detach: bool) -> int:
    """Build the image (cached by Modal after the first build), then run :func:`run_job` in it and return its exit
    code."""
    import modal  # noqa: PLC0415 - imported only to launch, so a dry run needs no Modal install

    tmp_dir = Path(tempfile.mkdtemp())
    overlay_file = tmp_dir / "overlay.tar.gz"
    overlay_file.write_bytes(overlay)
    meta_file = tmp_dir / "halo-overlay.json"
    meta_file.write_text(json.dumps(overlay_meta, indent=2), encoding="utf-8")
    remove = " ".join(f"/workspace/{name}" for name in OVERLAY_DIRS)
    image = (
        modal.Image.from_registry(spec["trainer_image"])
        .entrypoint([])
        # Only the legacy Image Builder needs these pins.
        .run_commands("pip install --upgrade 'typing_extensions>=4.14' 'aiohttp>=3.12'")
        .run_commands("python3 -m venv --without-pip /opt/vllm-env")
        .dockerfile_commands(
            [
                f"COPY --from={spec['vllm_image']} /usr/local/lib/python3.12/dist-packages {VLLM_SITE}",
                f"COPY --from={spec['vllm_image']} /opt/vllm_patches /opt/vllm_patches",
                f"COPY --from={spec['vllm_image']} /opt/nccl_compat /opt/nccl_compat",
            ]
        )
        .run_commands(
            "printf '%s\\n' '#!/bin/bash' "
            "'export PYTHONPATH=/opt/vllm_patches:/opt/nccl_compat PYTHONSAFEPATH=1' "
            f"'export VLLM_NCCL_SO_PATH={VLLM_SITE}/nvidia/nccl/lib/libnccl.so.2' "
            "'export VLLM_USE_V2_MODEL_RUNNER=1 VLLM_ENFORCE_STRICT_TOOL_CALLING=0 VLLM_SERVER_DEV_MODE=1' "
            "'exec /opt/vllm-env/bin/python -m vllm.entrypoints.cli.main \"$@\"' "
            "> /usr/local/bin/vllm && chmod +x /usr/local/bin/vllm"
        )
        .run_commands("pip install --no-cache-dir 'modal>=1.0'")
        .add_local_file(overlay_file, OVERLAY_PATH, copy=True)
        .add_local_file(meta_file, "/workspace/.halo-overlay.json", copy=True)
        .run_commands(f"rm -rf {remove} && tar -xzf {OVERLAY_PATH} -C /workspace && rm {OVERLAY_PATH}")
        .env(spec["env"])
    )
    app = modal.App(spec["app"])
    function = app.function(
        image=image,
        gpu=spec["gpu"],
        cpu=32,
        volumes={MOUNT_PATH: modal.Volume.from_name(VOLUME_NAME, create_if_missing=True, version=2)},
        secrets=[modal.Secret.from_name(name) for name in spec["secrets"]],
        timeout=int(spec["timeout_hours"] * 3600),
        memory=spec["memory_gb"] * 1024,
        serialized=True,
    )(run_job)
    with modal.enable_output(), app.run(detach=detach):
        return function.remote(spec)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("job", choices=list(METHODS))
    parser.add_argument("--config", default=None, help="Config path relative to the checkout (sft and grpo).")
    parser.add_argument("--gpu", default=None, help="Modal GPU, e.g. B200, H200, B200:4, H100:4 (default by job).")
    parser.add_argument("--timeout_hours", type=float, default=6.0)
    parser.add_argument("--memory_gb", type=int, default=128, help="Container memory (a 26B merge holds the model).")
    parser.add_argument("--set", action="append", default=[], help="KEY=YAML config override (repeatable).")
    parser.add_argument("--whitecircle_environment_id", default=None)
    parser.add_argument("--whitecircle_policy_ids", nargs="+", default=None, help="The ids the policy tool printed.")
    parser.add_argument("--sandbox_backend", default=None, help="Override environment_kwargs.sandbox_backend.")
    parser.add_argument(
        "--attach_modal_secret", action="store_true", help="Attach modal-secret (for exec runs using ModalSandbox)."
    )
    parser.add_argument("--output_dir", default=None, help="Override --output_dir on /mnt/halo (sft and grpo).")
    parser.add_argument("--report_to", default="none", choices=["none", "wandb"])
    parser.add_argument("--detach", action="store_true", help="Keep the job running after this process exits.")
    parser.add_argument("--dry_run", action="store_true", help="Print the job spec; build and start nothing.")
    argv = sys.argv[1:]
    split = argv.index("--") if "--" in argv else len(argv)
    options, args = parser.parse_args(argv[:split]), argv[split + 1 :]
    if (options.job == "exec") == (options.config is not None):
        raise SystemExit("sft and grpo take --config; exec takes a command after -- instead")

    spec = build_job_spec(options, args)
    print(json.dumps(spec, indent=2), flush=True)  # noqa: T201
    if options.dry_run:
        return
    if spec["placeholders"]:
        raise SystemExit(f"the config still holds placeholders at {spec['placeholders']}; set them before a launch")
    overlay, meta = build_overlay()
    print(f"[overlay] {meta['sha256'][:16]}: {meta['files']} files from git {meta['commit'][:12]}", flush=True)  # noqa: T201
    sys.exit(launch(spec, overlay, meta, options.detach))


if __name__ == "__main__":
    main()
