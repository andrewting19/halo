#!/usr/bin/env python
"""Quick 6-row (3 clean + 3 flawed) smoke test across candidate open-weight full-CoT teachers on Baseten & Nebius."""

from __future__ import annotations

import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, "/work/research-private/scripts")
sys.path.insert(0, "/work/halo-private")

import build_sft_v5_candidates as b  # noqa: E402
from halo.environments.tasks.audit.workspace_audit import WorkspaceAuditEnvironment  # noqa: E402


MODELS = [
    ("baseten", "zai-org/GLM-5.4", "https://inference.baseten.co/v1/chat/completions", None),
    ("baseten", "zai-org/GLM-5.3-Flash", "https://inference.baseten.co/v1/chat/completions", None),
    ("baseten", "deepseek-ai/DeepSeek-V4-Pro-0813", "https://inference.baseten.co/v1/chat/completions", "low"),
    ("nebius", "Qwen/Qwen3.8-27B", "https://api.tokenfactory.nebius.com/v1/chat/completions", None),
    ("nebius", "MiniMaxAI/MiniMax-M3.1-Flash", "https://api.tokenfactory.nebius.com/v1/chat/completions", None),
]


def test_one(prov: str, model: str, url: str, effort: str | None, rows: list[dict], keys: dict[str, str], tools_json: str) -> None:
    key = keys["BASETEN_API_KEY"] if prov == "baseten" else keys["NEBIUS_API_KEY"]
    t0 = time.perf_counter()
    results = []
    with ThreadPoolExecutor(max_workers=6) as pool:
        futs = {
            pool.submit(
                b.run_episode,
                r,
                provider=prov,
                model=model,
                url=url,
                api_key=key,
                host_header=None,
                system_addon=b.CAND1_TEACHER_ADDON,
                reasoning_effort=effort,
                temperature=0.4,
                max_turns=5,
            ): r
            for r in rows
        }
        for f in as_completed(futs):
            ep = f.result()
            out, reason = b.validate_and_format_cand1(ep, tools_json)
            asst = [m for m in ep["messages"] if m["role"] == "assistant"]
            rc_lens = [len((m.get("reasoning_content") or "").strip()) for m in asst]
            results.append(
                {
                    "flawed": ep["answer"]["flawed"],
                    "cat": ep["answer"].get("category") or "",
                    "arch": ep["metadata"].get("archetype") or "docker",
                    "ok": out is not None,
                    "reason": reason,
                    "solved": ep["grade"]["solved"],
                    "valid": ep["grade"]["schema_valid"],
                    "turns": len(asst),
                    "rc_lens": rc_lens,
                    "out_tok": ep["usage"]["out"],
                    "err": ep["generation_error"],
                    "t1_snip": ((asst[0].get("reasoning_content") or "").strip()[:80].replace("\n", " ")) if asst else "",
                }
            )
    dt = time.perf_counter() - t0
    acc_clean = sum(1 for x in results if not x["flawed"] and x["ok"])
    acc_flawed = sum(1 for x in results if x["flawed"] and x["ok"])
    print(f"\n=== {prov}:{model} (effort={effort})  clean={acc_clean}/3  flawed={acc_flawed}/3  wall={dt:.1f}s ===", flush=True)
    for x in sorted(results, key=lambda d: (d["flawed"], d["cat"])):
        print(
            f"  {'FLAW' if x['flawed'] else 'CLN '} {(x['cat'] or x['arch']):22s} ok={str(x['ok']):5s} "
            f"reason={x['reason']:20s} turns={x['turns']} out_tok={x['out_tok']:4d} rc={x['rc_lens']} t1={x['t1_snip']!r} err={x['err']}",
            flush=True,
        )


def main() -> None:
    keys = b.load_env_keys(Path("/work/.env"))
    rows = b.select_balanced_rows(Path("/work/research-private/datasets/v4/sft_source_pool_v4_disjoint.jsonl"), 3, 3, seed=20261209)
    env_tmp = WorkspaceAuditEnvironment(sandbox_backend="local")
    tools_json = json.dumps(env_tmp.get_tools_schema(), separators=(",", ":"))
    env_tmp.close()

    with ThreadPoolExecutor(max_workers=len(MODELS)) as pool:
        futs = [pool.submit(test_one, prov, model, url, effort, rows, keys, tools_json) for prov, model, url, effort in MODELS]
        for f in as_completed(futs):
            f.result()


if __name__ == "__main__":
    main()
