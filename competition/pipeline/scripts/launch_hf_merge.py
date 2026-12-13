#!/usr/bin/env python3
"""Merge a PEFT LoRA adapter into standalone Gemma 4 26B weights on HF Jobs cpu-performance ($0.16, ~5 min)."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from huggingface_hub import HfApi, Volume

REPO_ROOT = Path(__file__).resolve().parents[2]
HALO_ROOT = REPO_ROOT / "halo-private"
sys.path.insert(0, str(HALO_ROOT / "competition/scripts"))
import launch_hf_job as lhf  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--adapter-dir", required=True, help="Path under /outputs, e.g. /outputs/phase2_v8/sft-v8-keepall/checkpoint-510")
    parser.add_argument("--output-dir", required=True, help="Output merged path under /outputs")
    parser.add_argument("--flavor", default="cpu-performance")
    parser.add_argument("--timeout", default="45m")
    parser.add_argument("--name", default="halo-merge-26b")
    parser.add_argument("--bucket", default=os.environ.get("HALO_HF_BUCKET", lhf.DEFAULT_BUCKET))
    parser.add_argument("--token-env", default=os.environ.get("HALO_HF_TOKEN_ENV", "HF_TOKEN"))
    args = parser.parse_args()

    token = lhf.read_secret(args.token_env)
    api = HfApi(token=token)
    bucket = args.bucket
    packed, meta = lhf.build_overlay()
    overlay_key = f"code/{meta['sha256'][:16]}.tar.gz"
    api.batch_bucket_files(bucket, add=[(packed, overlay_key)])

    rel_out = args.output_dir.removeprefix("/outputs/").lstrip("/")
    merge_py = f"""
import os, subprocess, sys
from pathlib import Path
from huggingface_hub import HfApi

local_out = Path("/tmp/merged_model")
local_out.mkdir(parents=True, exist_ok=True)
cmd = [
    sys.executable,
    "scripts/after_training/merge_peft_adapters.py",
    "--adapter_dir", {args.adapter_dir!r},
    "--output_dir", str(local_out),
    "--streaming",
]
subprocess.run(cmd, check=True, cwd="/workspace")
files = sorted(p for p in local_out.rglob("*") if p.is_file() and not p.name.startswith(".tmp"))
shards = [p for p in files if p.suffix == ".safetensors"]
print(f"[hf_merge] Local merge done: {{len(files)}} files, {{len(shards)}} safetensors shards", flush=True)
assert len(shards) >= 1, "No safetensors shards produced!"
api = HfApi(token=os.environ["HF_TOKEN"])
adds = [(str(p), f"{rel_out}/{{p.relative_to(local_out)}}") for p in files]
print(f"[hf_merge] Uploading {{len(adds)}} files to bucket {bucket}/{rel_out} ...", flush=True)
api.batch_bucket_files({bucket!r}, add=adds)
print("[hf_merge] Atomic bucket upload COMPLETE!", flush=True)
"""
    script = lhf.container_command("exec", None, 1, args.flavor, ["python", "-c", merge_py], f"/outputs/{overlay_key}", meta)
    job = api.run_job(
        image="public.ecr.aws/whitecircle/halo:hopper-1.3.0",
        command=["bash", "-c", script],
        env={"HF_HOME": "/tmp/hf", "PYTHONUNBUFFERED": "1"},
        secrets={"HF_TOKEN": token},
        flavor=args.flavor,
        timeout=args.timeout,
        name=args.name,
        labels={"project": "halo-competition", "method": "merge-26b"},
        volumes=[Volume(type="bucket", source=bucket, mount_path="/outputs")],
    )
    print(f"[hf_merge] Started {job.id} ({job.url}) on {args.flavor}", flush=True)
    rc = lhf.follow(api, job.id, lhf.hourly_price(api, args.flavor))
    sys.exit(rc)


if __name__ == "__main__":
    main()
