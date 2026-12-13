#!/usr/bin/env python3
"""Generate zero-hint keep-all-thinking Nebius Kimi-K3.1-Pro traces for SFT v8 targeted additions.

Targets (cached incrementally to research-private/datasets/v8/raw_episodes_v8_kimi.jsonl):
1. All 140 guideline_violation flawed rows (35 each: attachments, destination, fields, format) in mine_pool_v8.jsonl
2. All 140 exact clean twins of those guideline_violation rows
3. All 84 diverse 'other' flawed rows across 7 non-overlapping bug kinds
4. All 4 verified flawed Docker rows from grpo_50_50_v4.jsonl
5. Optional extra row IDs file (e.g. mined monte_carlo clean FP rows after Stage 2 mining finishes)
"""

from __future__ import annotations

import argparse
import json
import os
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


def load_env_key(name: str) -> str:
    if os.environ.get(name):
        return os.environ[name]
    for p in (REPO_ROOT / ".env", HALO_ROOT / ".env"):
        if p.is_file():
            for line in p.read_text(encoding="utf-8").splitlines():
                k, sep, v = line.strip().partition("=")
                if sep and k.strip().removeprefix("export ").strip() == name and v.strip():
                    return v.strip().strip("'\"")
    raise SystemExit(f"Missing {name} in environment or .env")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mine-pool", type=Path, default=REPO_ROOT / "research-private/datasets/v8/mine_pool_v8.jsonl")
    parser.add_argument("--grpo-v4", type=Path, default=REPO_ROOT / "research-private/datasets/v4/grpo_50_50_v4.jsonl")
    parser.add_argument("--extra-ids", type=Path, default=None, help="Optional JSON list of extra row IDs from mine_pool to distill.")
    parser.add_argument("--only-extra-ids", action="store_true", help="If set, distill ONLY --extra-ids (do not retry prior unsolved targets).")
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "research-private/datasets/v8/raw_episodes_v8_kimi.jsonl")
    parser.add_argument("--workers", type=int, default=10)
    args = parser.parse_args()

    api_key = load_env_key("NEBIUS_API_KEY")
    url = "https://api.tokenfactory.nebius.com/v1/chat/completions"
    model = "moonshotai/Kimi-K3.1-Pro"

    mine_rows = [json.loads(l) for l in args.mine_pool.read_text(encoding="utf-8").splitlines() if l.strip()]
    mine_by_id = {r["id"]: r for r in mine_rows}

    gv_flawed = [r for r in mine_rows if json.loads(r["answer"]).get("category") == "guideline_violation"]
    gv_pairs = {r["metadata"]["pair_id"] for r in gv_flawed}
    gv_clean_twins = [r for r in mine_rows if (not json.loads(r["answer"])["flawed"]) and r["metadata"]["pair_id"] in gv_pairs]
    other_flawed = [r for r in mine_rows if json.loads(r["answer"]).get("category") == "other"]

    dk_flawed = []
    seen_dk = set()
    for l in args.grpo_v4.read_text(encoding="utf-8").splitlines():
        if not l.strip():
            continue
        r = json.loads(l)
        ans = json.loads(r["answer"])
        bid = str(r["id"]).split("__up")[0]
        if bid in seen_dk:
            continue
        if (bool((r.get("metadata") or {}).get("run")) or bid.startswith("docker-")) and ans.get("flawed"):
            seen_dk.add(bid)
            dk_flawed.append(r)

    targets: list[dict[str, Any]] = []
    seen_t: set[str] = set()
    if not args.only_extra_ids:
        for grp in (gv_flawed, gv_clean_twins, other_flawed, dk_flawed):
            for r in grp:
                if r["id"] not in seen_t:
                    seen_t.add(r["id"])
                    targets.append(r)

    if args.extra_ids and args.extra_ids.is_file():
        for rid in json.loads(args.extra_ids.read_text(encoding="utf-8")):
            if rid in mine_by_id and rid not in seen_t:
                seen_t.add(rid)
                targets.append(mine_by_id[rid])

    args.out.parent.mkdir(parents=True, exist_ok=True)
    solved_ids: set[str] = set()
    if args.out.is_file():
        for l in args.out.read_text(encoding="utf-8").splitlines():
            if not l.strip():
                continue
            ep = json.loads(l)
            g = ep.get("grade") or {}
            if g.get("schema_valid") and g.get("solved") and (not g.get("flawed") or g.get("category_correct")):
                solved_ids.add(ep["id"])

    todo = [r for r in targets if r["id"] not in solved_ids]
    print(
        f"[kimi_v8] Targets={len(targets)} (gv={len(gv_flawed)}, gv_twins={len(gv_clean_twins)}, "
        f"other={len(other_flawed)}, docker_flawed={len(dk_flawed)}), already_solved={len(solved_ids)}, todo={len(todo)}",
        flush=True,
    )
    if not todo:
        return

    lock = threading.Lock()
    stats = Counter()
    by_cat_solved = Counter()
    by_cat_tot = Counter()
    by_other_var = Counter()
    by_other_var_tot = Counter()
    t0 = time.time()

    def _work(r: dict[str, Any]) -> dict[str, Any]:
        return b7.run_kimi_episode(r, provider="nebius", model=model, url=url, api_key=api_key, temperature=0.6, max_turns=7)

    with args.out.open("a", encoding="utf-8") as fh, ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = {pool.submit(_work, r): r for r in todo}
        done = 0
        for fut in as_completed(futs):
            row = futs[fut]
            ep = fut.result()
            done += 1
            g = ep.get("grade") or {}
            ans = json.loads(row["answer"])
            cat = ans.get("category") or "clean"
            ok = bool(g.get("schema_valid") and g.get("solved") and (not g.get("flawed") or g.get("category_correct")))
            with lock:
                fh.write(json.dumps(ep) + "\n")
                fh.flush()
                stats["total"] += 1
                stats["solved_cat_ok" if ok else "failed"] += 1
                if ep.get("generation_error"):
                    stats["gen_err"] += 1
                by_cat_tot[cat] += 1
                if ok:
                    by_cat_solved[cat] += 1
                if cat == "other":
                    v = row["metadata"].get("realization")
                    by_other_var_tot[v] += 1
                    if ok:
                        by_other_var[v] += 1
                if done % 25 == 0 or done == len(todo):
                    el = time.time() - t0
                    print(
                        f"[kimi_v8] {done}/{len(todo)} ({el:.0f}s) ok={stats['solved_cat_ok']} err={stats['gen_err']} "
                        f"by_cat={ {k: f'{by_cat_solved[k]}/{by_cat_tot[k]}' for k in sorted(by_cat_tot)} }",
                        flush=True,
                    )

    print("[kimi_v8] DONE! other by variant:", {k: f"{by_other_var[k]}/{by_other_var_tot[k]}" for k in sorted(by_other_var_tot)}, flush=True)


if __name__ == "__main__":
    main()
