#!/usr/bin/env python3
"""Generate 72 diverse model-code 'other' rows across all 6 training archetypes (zero overlap with held-out
silent_error_or_unit_masking) and distill them + retry the 2 remaining flawed Docker rows via Nebius Kimi-K3.1-Pro.
"""

from __future__ import annotations

import json
import random
import sys
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
HALO_ROOT = REPO_ROOT / "halo-private"
sys.path.insert(0, str(HALO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "research-private/scripts"))

import build_sft_v7 as b7  # noqa: E402
import build_v8_mine_pool as vm  # noqa: E402
import competition.data.generate_workspaces as gw  # noqa: E402
from generate_v8_kimi_traces import load_env_key  # noqa: E402

# 6 genuinely diverse model-code implementation bugs (one per training archetype), zero unit scaling / try-except / row-drop:
# (archetype_key, old_line, clean_line, bad_line)
MODEL_OTHER_BUGS = {
    "walk_forward": (
        "    return fmean(known[-window:])",
        "    return float(fmean(known[-window:]))",
        "    return fmean(known[:window])",
    ),
    "text_classification": (
        "        scores = {label: exp(5 * sum(v * centroid[t] for t, v in vector.items()))",
        "        scores = {label: exp(5.0 * sum(v * centroid[t] for t, v in vector.items()))",
        "        scores = {label: exp(-5 * sum(v * centroid[t] for t, v in vector.items()))",
    ),
    "unit_regression": (
        "    return slope, y0 - slope * x0",
        "    return slope, float(y0 - slope * x0)",
        "    return slope, y0 + slope * x0",
    ),
    "bm25_retrieval": (
        "            idf = log(1 + (len(lengths) - len(posting) + 0.5) / (len(posting) + 0.5))",
        "            idf = log(1.0 + (len(lengths) - len(posting) + 0.5) / (len(posting) + 0.5))",
        "            idf = log(1 + (len(posting) + 0.5) / (len(lengths) + 0.5))",
    ),
    "kpi_etl": (
        "FROM (SELECT *, row_number() OVER (PARTITION BY order_id ORDER BY revision DESC) AS rank FROM ledger)",
        "FROM (SELECT *, row_number() OVER (PARTITION BY order_id ORDER BY revision DESC, cents DESC) AS rank FROM ledger)",
        "FROM (SELECT *, row_number() OVER (PARTITION BY order_id ORDER BY revision ASC) AS rank FROM ledger)",
    ),
    "monte_carlo": (
        "    drift = rate - volatility ** 2 / 2",
        "    drift = float(rate - volatility ** 2 / 2)",
        "    drift = rate + volatility ** 2 / 2",
    ),
}


def build_model_other_rows(seed: int = 202612119, per_arch: int = 12) -> list[dict[str, Any]]:
    projects = {p.key: p for p in gw.PROJECTS["train"]}
    out_rows: list[dict[str, Any]] = []
    idx = 90_000
    for arch_idx, (arch_key, (old_line, clean_line, bad_line)) in enumerate(MODEL_OTHER_BUGS.items()):
        proj = projects[arch_key]
        got = 0
        tries = 0
        while got < per_arch and tries < 200:
            tries += 1
            idx += 1
            common, parent, paths, case, layout = vm.make_common(proj, seed, idx, f"model-other-{arch_key}")
            cli = gw.CLI_BLOCKS[layout.randrange(len(gw.CLI_BLOCKS))]
            assert old_line in common[proj.model], f"Missing anchor in {arch_key}"
            clean = dict(common)
            bad = dict(common)
            clean[proj.entry] = gw._driver(proj, paths, {}, cli, None)
            bad[proj.entry] = gw._driver(proj, paths, {}, cli, None)
            clean[proj.model] = common[proj.model].replace(old_line, clean_line, 1)
            bad[proj.model] = common[proj.model].replace(old_line, bad_line, 1)

            c_rc, c_out = gw._execute(clean, proj.entry)
            b_rc, b_out = gw._execute(bad, proj.entry)
            if (c_rc, c_out) == (b_rc, b_out):
                continue
            gw._record(proj, clean, case)
            gw._record(proj, bad, case)

            pair = gw.fingerprint(["v8-model-other", seed, idx, arch_key])[:20]
            shared = {
                "source": gw.PUBLIC_SOURCE,
                "license": "Apache-2.0",
                "archetype": proj.key,
                "domain": proj.title,
                "pair_id": pair,
                "generator_split": "v8_model_other",
                "seed": seed,
                "template_index": idx,
                "realization": arch_idx,
                "primary_code": proj.entry,
                "manifest": gw.MANIFEST,
                "replay_command": f"python {proj.entry}",
                "executable_fixture": True,
                "unseen_twin": False,
            }
            out_rows.append(
                gw.make_row(
                    gw.fingerprint([pair, "mutated"])[:24],
                    "train",
                    bad,
                    gw.change(parent, bad),
                    category="other",
                    target=proj.model,
                    quote=bad_line,
                    **shared,
                )
            )
            got += 1
        assert got == per_arch, f"{arch_key}: only built {got}/{per_arch}"
    return out_rows


def main() -> None:
    rows = build_model_other_rows(per_arch=12)
    pool_path = REPO_ROOT / "research-private/datasets/v8/model_other_v8.jsonl"
    pool_path.parent.mkdir(parents=True, exist_ok=True)
    gw.write_jsonl(pool_path, rows, encode_rows=True)
    encoded_rows = [json.loads(l) for l in pool_path.read_text(encoding="utf-8").splitlines() if l.strip()]

    # Also grab the 2 remaining unsolved flawed Docker rows from grpo_50_50_v4.jsonl
    retry_dk_ids = {"docker-0e7c31bcebb3b1435dc99e8a3053be8d75f0d791", "docker-4702035d850eb24cc0cf6d8e16b04eee4334af10"}
    dk_rows = []
    for l in (REPO_ROOT / "research-private/datasets/v4/grpo_50_50_v4.jsonl").read_text(encoding="utf-8").splitlines():
        if not l.strip():
            continue
        r = json.loads(l)
        if str(r["id"]).split("__up")[0] in retry_dk_ids:
            dk_rows.append(r)

    targets = encoded_rows + dk_rows + dk_rows  # 2 retries each on the 2 Docker rows
    api_key = load_env_key("NEBIUS_API_KEY")
    url = "https://api.tokenfactory.nebius.com/v1/chat/completions"
    model = "moonshotai/Kimi-K3.1-Pro"
    out_path = REPO_ROOT / "research-private/datasets/v8/raw_episodes_v8_kimi.jsonl"

    print(f"[kimi_other_v8] Distilling {len(encoded_rows)} model-code 'other' rows + {len(dk_rows)*2} Docker retries...", flush=True)
    lock = threading.Lock()
    by_arch_ok = Counter()
    by_arch_tot = Counter()
    dk_ok = 0
    t0 = time.time()

    def _work(r: dict[str, Any]) -> dict[str, Any]:
        return b7.run_kimi_episode(r, provider="nebius", model=model, url=url, api_key=api_key, temperature=0.6, max_turns=7)

    with out_path.open("a", encoding="utf-8") as fh, ThreadPoolExecutor(max_workers=10) as pool:
        futs = {pool.submit(_work, r): r for r in targets}
        done = 0
        for fut in as_completed(futs):
            row = futs[fut]
            ep = fut.result()
            done += 1
            g = ep.get("grade") or {}
            ok = bool(g.get("schema_valid") and g.get("solved") and (not g.get("flawed") or g.get("category_correct")))
            arch = (row.get("metadata") or {}).get("archetype") or "docker"
            with lock:
                fh.write(json.dumps(ep) + "\n")
                fh.flush()
                if arch == "docker":
                    if ok:
                        dk_ok += 1
                else:
                    by_arch_tot[arch] += 1
                    if ok:
                        by_arch_ok[arch] += 1
                if done % 20 == 0 or done == len(targets):
                    print(
                        f"[kimi_other_v8] {done}/{len(targets)} ({time.time()-t0:.0f}s) dk_ok={dk_ok} "
                        f"by_arch={ {k: f'{by_arch_ok[k]}/{by_arch_tot[k]}' for k in sorted(by_arch_tot)} }",
                        flush=True,
                    )
    print("[kimi_other_v8] COMPLETE!", flush=True)


if __name__ == "__main__":
    main()
