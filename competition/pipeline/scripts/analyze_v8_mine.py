#!/usr/bin/env python3
"""Analyze v7b-ep3 600-row x 2-seed mining trajectories from HF Jobs:
1. Extract up to 35 hard clean monte_carlo rows where v7b-ep3 flagged falsely (for Kimi SFT v8 top-up).
2. Summarize failure rates by category / subtype / archetype and variance (0/2, 1/2, 2/2).
3. Build a strictly SFT-disjoint, heldout-disjoint 50/50 mined GRPO pool (`grpo_v8_mined.jsonl`) after SFT v8 is built.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mine-dir", type=Path, default=REPO_ROOT / "research-private/results/phase2_v8/mine_v7b")
    parser.add_argument("--mine-pool", type=Path, default=REPO_ROOT / "research-private/datasets/v8/mine_pool_v8.jsonl")
    parser.add_argument("--grpo-v6", type=Path, default=REPO_ROOT / "research-private/datasets/v6/grpo_50_50_v6.jsonl")
    parser.add_argument("--out-hard-mc", type=Path, default=REPO_ROOT / "research-private/datasets/v8/hard_mc_ids_v8.json")
    parser.add_argument("--sft-v8-arrow", type=Path, default=None, help="If given, build SFT-disjoint grpo_v8_mined.jsonl")
    parser.add_argument("--out-grpo", type=Path, default=REPO_ROOT / "research-private/datasets/v8/grpo_v8_mined.jsonl")
    parser.add_argument("--max-hard-mc", type=int, default=35)
    parser.add_argument("--seed", type=int, default=20261211)
    args = parser.parse_args()

    pool_rows = load_jsonl(args.mine_pool)
    pool_by_id = {str(r["id"]): r for r in pool_rows}

    traj_files = sorted(args.mine_dir.glob("seed*/trajectories.jsonl"))
    if not traj_files:
        raise SystemExit(f"No seed*/trajectories.jsonl under {args.mine_dir}")

    per_id: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for tf in traj_files:
        for row in load_jsonl(tf):
            if row.get("type") != "episode":
                continue
            per_id[str(row["id"])].append(row)

    print(f"[mine] Loaded {len(traj_files)} seeds, {len(per_id)} unique IDs", flush=True)

    # Categorize outcomes per ID
    variance_by_bucket: dict[str, Counter[str]] = defaultdict(Counter)
    hard_mc_candidates: list[tuple[int, float, str]] = []
    mined_by_id: dict[str, dict[str, Any]] = {}

    for rid, eps in per_id.items():
        src = pool_by_id.get(rid)
        if src is None:
            continue
        ans = json.loads(src["answer"])
        meta = src.get("metadata") or {}
        flawed = bool(ans["flawed"])
        cat = ans.get("category") or "clean"
        arch = meta.get("archetype") or "unknown"

        n_seeds = len(eps)
        n_solved = 0
        n_flagged = 0
        scores = []
        for ep in eps:
            g = (ep.get("info") or {}).get("audit_grade") or {}
            scores.append(float(g.get("score", ep.get("reward", 0.0))))
            if g.get("flagged"):
                n_flagged += 1
            if g.get("solved"):
                n_solved += 1

        bucket = f"clean:{arch}" if not flawed else f"flawed:{cat}"
        variance_by_bucket[bucket][f"{n_solved}/{n_seeds}"] += 1
        mean_sc = sum(scores) / max(1, len(scores))
        mined_by_id[rid] = {
            "id": rid,
            "flawed": flawed,
            "category": cat,
            "archetype": arch,
            "n_solved": n_solved,
            "n_seeds": n_seeds,
            "n_flagged": n_flagged,
            "mean_score": mean_sc,
        }
        if not flawed and arch == "monte_carlo" and n_flagged > 0:
            hard_mc_candidates.append((-n_flagged, mean_sc, rid))

    print("\n=== Mining Solve Rates (solved/seeds) ===", flush=True)
    for b in sorted(variance_by_bucket):
        c = variance_by_bucket[b]
        tot = sum(c.values())
        print(f"  {b:32s} total={tot:3d}  {dict(sorted(c.items()))}", flush=True)

    # Sort hardest monte_carlo FPs first (2/2 FP, then 1/2 FP, lowest score first)
    hard_mc_candidates.sort()
    hard_mc_ids = [rid for _, _, rid in hard_mc_candidates[: args.max_hard_mc]]
    args.out_hard_mc.parent.mkdir(parents=True, exist_ok=True)
    args.out_hard_mc.write_text(json.dumps(hard_mc_ids, indent=2) + "\n", encoding="utf-8")
    print(
        f"\n[mine] Found {len(hard_mc_candidates)} clean monte_carlo rows with >=1 FP; saved top {len(hard_mc_ids)} to {args.out_hard_mc}",
        flush=True,
    )

    if args.sft_v8_arrow is None:
        return

    # Build SFT-disjoint, heldout-disjoint 50/50 mined GRPO pool
    from datasets import load_from_disk

    dsd = load_from_disk(str(args.sft_v8_arrow))
    forbidden_ids: set[str] = set()
    forbidden_pairs: set[str] = set()
    for split in dsd:
        for r in dsd[split]:
            pid = str(r.get("parent_id") or "").split("__up")[0]
            pair_id = str(r.get("pair_id") or "")
            if pid:
                forbidden_ids.add(pid)
            if pair_id:
                forbidden_pairs.add(pair_id)

    from difflib import SequenceMatcher

    forbidden_unseen_quotes: set[str] = set()
    for fp in (
        REPO_ROOT / "research-private/datasets/v4/eval_v4.jsonl",
        REPO_ROOT / "research-private/datasets/v4/fresh_eval_v4.jsonl",
        REPO_ROOT / "research-private/datasets/v4/val_gate_v4.jsonl",
        REPO_ROOT / "research-private/datasets/v5/val_unseen_gate_v5.jsonl",
        REPO_ROOT / "research-private/datasets/v6/val_ood_v6.jsonl",
    ):
        for r in load_jsonl(fp):
            forbidden_ids.add(str(r["id"]).split("__up")[0])
            meta = r.get("metadata") or {}
            pid = meta.get("pair_id")
            if pid:
                forbidden_pairs.add(str(pid))
            ans = json.loads(r["answer"]) if isinstance(r.get("answer"), str) else (r.get("answer") or {})
            if ans.get("flawed") and (meta.get("is_unseen_family") or ans.get("category") == "other"):
                tq = str(meta.get("target_quote") or "").strip()
                if tq:
                    forbidden_unseen_quotes.add(tq)

    def is_allowed(r: dict[str, Any]) -> bool:
        rid = str(r["id"]).split("__up")[0]
        meta = r.get("metadata") or {}
        pid = str(meta.get("pair_id") or "")
        if rid in forbidden_ids or (pid and pid in forbidden_pairs):
            return False
        # Exclude v8_mine_other variants 2 and 5 (high similarity to held-out unseen quotes)
        if meta.get("generator_split") == "v8_mine_other" and meta.get("realization") in (2, 5):
            return False
        tq = str(meta.get("target_quote") or "").strip()
        if tq:
            if tq in forbidden_unseen_quotes:
                return False
            for fq in forbidden_unseen_quotes:
                if SequenceMatcher(None, tq, fq).ratio() >= 0.75:
                    return False
        return True

    # Collect candidates from mine_pool_v8 (prioritizing 1/2 high-variance, then 0/2 hard, then 2/2) + grpo_50_50_v6
    rng = random.Random(args.seed)
    flawed_hi_var: list[dict[str, Any]] = []
    flawed_zero: list[dict[str, Any]] = []
    flawed_other: list[dict[str, Any]] = []
    clean_hi_var: list[dict[str, Any]] = []
    clean_zero: list[dict[str, Any]] = []
    clean_other: list[dict[str, Any]] = []
    seen_base_ids: set[str] = set()

    for r in pool_rows:
        if not is_allowed(r):
            continue
        rid = str(r["id"]).split("__up")[0]
        if rid in seen_base_ids:
            continue
        seen_base_ids.add(rid)
        info = mined_by_id.get(rid)
        ans = json.loads(r["answer"])
        if ans["flawed"]:
            if info and 0 < info["n_solved"] < info["n_seeds"]:
                flawed_hi_var.append(r)
            elif info and info["n_solved"] == 0:
                flawed_zero.append(r)
            else:
                flawed_other.append(r)
        else:
            if info and 0 < info["n_solved"] < info["n_seeds"]:
                clean_hi_var.append(r)
            elif info and info["n_solved"] == 0:
                clean_zero.append(r)
            else:
                clean_other.append(r)

    if args.grpo_v6.is_file():
        for r in load_jsonl(args.grpo_v6):
            if not is_allowed(r):
                continue
            rid = str(r["id"]).split("__up")[0]
            if rid in seen_base_ids:
                continue
            seen_base_ids.add(rid)
            ans = json.loads(r["answer"])
            if ans["flawed"]:
                flawed_other.append(r)
            else:
                clean_other.append(r)

    for lst in (flawed_hi_var, flawed_zero, flawed_other, clean_hi_var, clean_zero, clean_other):
        rng.shuffle(lst)

    # Assemble 50/50 pool: up to 350 flawed + 350 clean, prioritizing mined high-variance and hard rows
    flawed_all = flawed_hi_var + flawed_zero + flawed_other
    clean_all = clean_hi_var + clean_zero + clean_other
    n_side = min(len(flawed_all), len(clean_all), 350)
    chosen = flawed_all[:n_side] + clean_all[:n_side]
    rng.shuffle(chosen)

    args.out_grpo.parent.mkdir(parents=True, exist_ok=True)
    with args.out_grpo.open("w", encoding="utf-8") as fout:
        for r in chosen:
            fout.write(json.dumps(r, ensure_ascii=False) + "\n")

    stats = {
        "total": len(chosen),
        "flawed": n_side,
        "clean": n_side,
        "flawed_breakdown": {"hi_var_1of2": len(flawed_hi_var), "hard_0of2": len(flawed_zero), "pool_other": len(flawed_other)},
        "clean_breakdown": {"hi_var_1of2": len(clean_hi_var), "hard_0of2": len(clean_zero), "pool_other": len(clean_other)},
        "flawed_by_cat": dict(Counter(json.loads(r["answer"])["category"] for r in chosen if json.loads(r["answer"])["flawed"])),
        "clean_by_arch": dict(Counter((r.get("metadata") or {}).get("archetype") or "docker" for r in chosen if not json.loads(r["answer"])["flawed"])),
    }
    stats_path = REPO_ROOT / "halo-private/competition/results/phase2_v8/grpo_v8_mined_stats.json"
    stats_path.parent.mkdir(parents=True, exist_ok=True)
    stats_path.write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    print("\n=== Built grpo_v8_mined.jsonl ===", flush=True)
    print(json.dumps(stats, indent=2), flush=True)


if __name__ == "__main__":
    main()
