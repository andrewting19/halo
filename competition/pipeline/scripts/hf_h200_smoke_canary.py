#!/usr/bin/env python3
"""HF Jobs h200 smoke canary: verifies 26B-A4B SFT VRAM/speed AND vLLM availability on Hopper H200 (141 GB)."""

from __future__ import annotations

import json
import shutil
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
        stop_evt.wait(1.0)


def main() -> None:
    out_dir = Path("/outputs/phase2_v6/hf_h200_smoke")
    out_dir.mkdir(parents=True, exist_ok=True)
    report: dict = {"gpu": "", "vllm_bin": shutil.which("vllm"), "vllm_import": None, "sft_canary": {}, "eval_canary": {}}

    report["gpu"] = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"], text=True
    ).strip()
    try:
        import vllm  # type: ignore

        report["vllm_import"] = getattr(vllm, "__version__", "present")
    except Exception as exc:
        report["vllm_import"] = f"MISSING: {exc}"

    print("[hf_smoke] Environment probe:", json.dumps(report, indent=2), flush=True)

    # 1. 5-step 26B-A4B LoRA SFT micro-canary on H200 (141 GB)
    base_cfg = yaml.safe_load(Path("/workspace/competition/configs/gemma4-26b-a4b-audit-sft-lora.yaml").read_text())
    base_cfg["dataset"] = ["/outputs/datasets/v6_clean/sft_v6_carry1_arrow"]
    base_cfg["test_size"] = None
    base_cfg["train_on_last_assistant_only"] = True
    base_cfg["learning_rate"] = 1e-5
    base_cfg["gradient_accumulation_steps"] = 16
    base_cfg["warmup_steps"] = 2
    base_cfg["max_steps"] = 5
    base_cfg["eval_strategy"] = "no"
    base_cfg["save_strategy"] = "no"
    base_cfg["report_to"] = "none"
    base_cfg["output_dir"] = "/tmp/hf_sft_smoke"
    cfg_path = Path("/tmp/hf_sft_smoke.yaml")
    cfg_path.write_text(yaml.safe_dump(base_cfg, sort_keys=False), encoding="utf-8")

    stop_evt = threading.Event()
    peak = [0]
    t_poll = threading.Thread(target=poll_gpu_mem, args=(stop_evt, peak), daemon=True)
    t_poll.start()
    t0 = time.time()
    proc = subprocess.run(
        ["halo", "launch", "sft", str(cfg_path), "--nproc", "1"],
        capture_output=True,
        text=True,
    )
    elapsed = round(time.time() - t0, 1)
    stop_evt.set()
    t_poll.join(timeout=5)
    (out_dir / "sft_smoke.log").write_text(proc.stdout + "\n--- STDERR ---\n" + proc.stderr, encoding="utf-8")
    report["sft_canary"] = {
        "returncode": proc.returncode,
        "elapsed_s": elapsed,
        "peak_vram_mib": peak[0],
        "tail": (proc.stdout + "\n" + proc.stderr)[-1800:],
    }
    print(f"[hf_smoke] 5-step 26B SFT rc={proc.returncode} elapsed={elapsed}s peak_vram={peak[0]} MiB", flush=True)

    # 2. If vLLM is present in hopper-1.3.0, also run a 10-row val_ood_v6 eval smoke
    adapter_dir = Path("/outputs/phase2_v6/sft-v6-carry1/checkpoint-512")
    if report["vllm_bin"] and adapter_dir.is_dir():
        t1 = time.time()
        ecmd = [
            sys.executable,
            "competition/eval/eval_audit.py",
            "--serve",
            "google/gemma-4-26B-A4B-it",
            "--adapter",
            str(adapter_dir),
            "--model",
            "sft-v6-ep2",
            "--dataset",
            "/outputs/datasets/v6/val_ood_v6.jsonl",
            "--num_examples",
            "10",
            "--output_dir",
            str(out_dir / "eval10"),
            "--seeds",
            "0",
            "--max_workers",
            "10",
            "--training_config",
            "competition/configs/gemma4-26b-a4b-audit-env-grpo-control-lora.yaml",
            "--temperature",
            "1.0",
            "--top_p",
            "1.0",
            "--max_turns",
            "16",
            "--reasoning_effort",
            "medium",
            "--carry_reasoning",
            "--sandbox_backend",
            "local",
            "--save_reasoning",
            "--vllm_arg=--moe-backend",
            "--vllm_arg=triton",
            "--vllm_arg=--enable-prefix-caching",
            "--vllm_arg=--max-model-len",
            "--vllm_arg=49152",
            "--vllm_arg=--gpu-memory-utilization",
            "--vllm_arg=0.85",
        ]
        eproc = subprocess.run(ecmd, capture_output=True, text=True)
        e_elapsed = round(time.time() - t1, 1)
        (out_dir / "eval_smoke.log").write_text(eproc.stdout + "\n--- STDERR ---\n" + eproc.stderr, encoding="utf-8")
        report["eval_canary"] = {
            "returncode": eproc.returncode,
            "elapsed_s": e_elapsed,
            "tail": (eproc.stdout + "\n" + eproc.stderr)[-1800:],
        }
        print(f"[hf_smoke] 10-row eval rc={eproc.returncode} elapsed={e_elapsed}s", flush=True)
    else:
        report["eval_canary"] = {
            "skipped": True,
            "reason": f"vllm_bin={report['vllm_bin']}, adapter_exists={adapter_dir.is_dir()}",
        }

    (out_dir / "smoke_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("[hf_smoke] FINAL REPORT:", json.dumps(report, indent=2), flush=True)
    if proc.returncode != 0:
        sys.exit(proc.returncode)


if __name__ == "__main__":
    main()
