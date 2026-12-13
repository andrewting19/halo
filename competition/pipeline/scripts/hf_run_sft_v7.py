#!/usr/bin/env python3
"""Run Halo SFT v7 on HuggingFace Jobs H200 with peak VRAM telemetry and loss-kwargs verification."""

from __future__ import annotations

import inspect
import json
import subprocess
import sys
import threading
import time
from pathlib import Path
import yaml


def poll_gpu_mem(stop_evt: threading.Event, peak: list[int]) -> None:
    while not stop_evt.is_set():
        try:
            out = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                text=True,
                timeout=5,
            )
            used = max(int(x.strip()) for x in out.splitlines() if x.strip())
            if used > peak[0]:
                peak[0] = used
        except Exception:
            pass
        stop_evt.wait(2.0)


def main() -> None:
    if len(sys.argv) < 2:
        raise SystemExit("Usage: hf_run_sft_v7.py <config_yaml> [extra halo overrides...]")
    cfg_path = Path(sys.argv[1])
    extra = sys.argv[2:]
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    out_dir = Path(cfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    gpu = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"], text=True
    ).strip()
    accepts_loss_kwargs: bool | None = None
    try:
        from transformers import AutoModelForCausalLM, Gemma4ForConditionalGeneration

        sig = inspect.signature(Gemma4ForConditionalGeneration.forward)
        accepts_loss_kwargs = any(
            p.kind == inspect.Parameter.VAR_KEYWORD or name == "num_items_in_batch"
            for name, p in sig.parameters.items()
        )
    except Exception:
        pass
    print(f"[hf_sft_v7] GPU={gpu} Gemma4_accepts_loss_kwargs={accepts_loss_kwargs} cfg={cfg_path}", flush=True)

    stop_evt = threading.Event()
    peak = [0]
    t_poll = threading.Thread(target=poll_gpu_mem, args=(stop_evt, peak), daemon=True)
    t_poll.start()
    t0 = time.time()
    cmd = ["halo", "launch", "sft", str(cfg_path), "--nproc", "1"]
    if extra:
        cmd += ["--", *extra]
    proc = subprocess.run(cmd)
    elapsed = round(time.time() - t0, 1)
    stop_evt.set()
    t_poll.join(timeout=5)

    summary = {
        "config": str(cfg_path),
        "extra_overrides": extra,
        "gpu": gpu,
        "gemma4_accepts_loss_kwargs": accepts_loss_kwargs,
        "returncode": proc.returncode,
        "elapsed_s": elapsed,
        "peak_vram_mib": peak[0],
        "checkpoints": sorted(p.name for p in out_dir.glob("checkpoint-*") if p.is_dir()),
    }
    (out_dir / "train_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("[hf_sft_v7] SUMMARY:", json.dumps(summary, indent=2), flush=True)
    sys.exit(proc.returncode)


if __name__ == "__main__":
    main()
