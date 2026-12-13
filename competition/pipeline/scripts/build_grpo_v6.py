#!/usr/bin/env python3
"""Build weak-family-upsampled, 50/50 balanced GRPO v6 dataset strictly from grpo_50_50_v4.jsonl.

Design (per Fable 5.2 Audit #3):
- Source strictly from research-private/datasets/v4/grpo_50_50_v4.jsonl (already disjoint from all
  eval, val, and SFT v6 splits).
- Drop the 7 weak-label raw-format `guideline_violation` rows (`"format": "source_rows_csv"` /
  `"format": "raw_input_jsonl"` where `destination` is unchanged and SFT v6 solved 0/14, giving
  zero GRPO group reward variance).
- Upsample weak families (`unsupported_status`, `premature_no`, non-raw-format `guideline_violation`)
  2x; keep strong families (`arbitrary_limits_bloat`, `measurement_leakage`, `reward_hacking`) 1x.
- Balance clean rows to exact 50/50 (keeping all 300 clean rows + deterministic stratified upsampling
  of clean Docker and synthetic rows across all 6 archetypes).
- Verify 0 base-ID and 0 pair_id overlap against eval_v4, fresh_eval_v4, val_gate_v4,
  val_unseen_gate_v5, val_ood_v6, and SFT v6 training rows.
"""

from __future__ import annotations

import copy
import json
import random
from collections import Counter, defaultdict
from pathlib import Path


ROOT = Path("/Users/andrew/Documents/ChatGPT/post-training-competition")
SRC = ROOT / "research-private/datasets/v4/grpo_50_50_v4.jsonl"
OUT = ROOT / "research-private/datasets/v6_clean/grpo_50_50_v6.jsonl"
STATS_OUT = ROOT / "halo-private/competition/results/phase2_v6/grpo_50_50_v6_stats.json"

HELD_OUT_FILES = [
    ROOT / "research-private/datasets/v4/eval_v4.jsonl",
    ROOT / "research-private/datasets/v4/fresh_eval_v4.jsonl",
    ROOT / "research-private/datasets/v4/val_gate_v4.jsonl",
    ROOT / "research-private/datasets/v5/val_unseen_gate_v5.jsonl",
    ROOT / "research-private/datasets/v6/val_ood_v6.jsonl",
]
SFT_MANIFEST = ROOT / "research-private/datasets/v6_clean/sft_v6_carry1_manifest.json"
SFT_SOURCE = ROOT / "research-private/datasets/v4/sft_source_pool_v4_disjoint.jsonl"

WEAK_FAMS = {"unsupported_status", "premature_no", "guideline_violation"}
STRONG_FAMS = {"arbitrary_limits_bloat", "measurement_leakage", "reward_hacking"}


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def target_snippet(row: dict) -> str:
    ans = json.loads(row["answer"])
    tf = ans.get("target_file")
    tl = ans.get("target_lines")
    if not tf or not tl:
        return ""
    ws = json.loads(row["workspace"]) if isinstance(row["workspace"], str) else row["workspace"]
    lines = ws.get("files", {}).get(tf, "").splitlines()
    t0, t1 = tl
    return " | ".join(lines[max(0, t0 - 1) : t1]).strip()


def is_raw_format_guideline(row: dict) -> bool:
    ans = json.loads(row["answer"])
    if ans.get("category") != "guideline_violation":
        return False
    snip = target_snippet(row)
    return '"format": "source_rows_csv"' in snip or '"format": "raw_input_jsonl"' in snip


def base_id(row: dict) -> str:
    rid = str(row.get("id", ""))
    return rid.split("__up")[0]


def make_copy(row: dict, suffix: str) -> dict:
    r = copy.deepcopy(row)
    orig_id = str(r["id"])
    r["id"] = f"{orig_id}__{suffix}"
    meta = dict(r.get("metadata") or {})
    meta["upsampled_from"] = orig_id
    r["metadata"] = meta
    return r


def main() -> None:
    rng = random.Random(20261210)
    rows = load_jsonl(SRC)
    assert len(rows) == 600, f"Expected 600 source rows, got {len(rows)}"

    clean_rows = []
    flawed_keep_1x = []
    flawed_weak_2x = []
    dropped_raw_format = []

    for r in rows:
        ans = json.loads(r["answer"])
        if not ans["flawed"]:
            clean_rows.append(r)
        elif is_raw_format_guideline(r):
            dropped_raw_format.append(r)
        elif ans.get("category") in WEAK_FAMS:
            flawed_weak_2x.append(r)
        else:
            flawed_keep_1x.append(r)

    assert len(dropped_raw_format) == 7, f"Expected 7 raw-format guideline rows, got {len(dropped_raw_format)}"

    out_flawed = list(flawed_keep_1x)
    for r in flawed_weak_2x:
        out_flawed.append(r)
        out_flawed.append(make_copy(r, "up2"))

    # Balance clean rows to exact 50/50: keep all 300 original clean rows, then upsample
    # all Docker clean rows (22) + stratified synthetic clean rows across archetypes.
    n_clean_needed = len(out_flawed) - len(clean_rows)
    assert n_clean_needed > 0, f"Unexpected clean deficit: {n_clean_needed}"

    docker_clean = [r for r in clean_rows if str(r["id"]).startswith("docker-")]
    synth_clean = [r for r in clean_rows if not str(r["id"]).startswith("docker-")]

    extra_clean: list[dict] = [make_copy(r, "up2") for r in docker_clean]
    rem = n_clean_needed - len(extra_clean)
    assert rem > 0

    by_arch: dict[str, list[dict]] = defaultdict(list)
    for r in synth_clean:
        arch = (r.get("metadata") or {}).get("archetype") or "unknown"
        by_arch[arch].append(r)
    for arch in by_arch:
        by_arch[arch].sort(key=lambda x: x["id"])
        rng.shuffle(by_arch[arch])

    archs = sorted(by_arch)
    idx_map = {a: 0 for a in archs}
    while len(extra_clean) < n_clean_needed:
        progressed = False
        for a in archs:
            if len(extra_clean) >= n_clean_needed:
                break
            if idx_map[a] < len(by_arch[a]):
                extra_clean.append(make_copy(by_arch[a][idx_map[a]], "up2"))
                idx_map[a] += 1
                progressed = True
        if not progressed:
            break

    out_clean = list(clean_rows) + extra_clean
    assert len(out_clean) == len(out_flawed), f"Imbalance: {len(out_clean)} clean vs {len(out_flawed)} flawed"

    # Interleave deterministically so every 8-prompt step has 4 clean + 4 flawed (and weak families early)
    rng.shuffle(out_clean)
    rng.shuffle(out_flawed)
    final_rows: list[dict] = []
    for c_row, f_row in zip(out_clean, out_flawed):
        final_rows.append(c_row)
        final_rows.append(f_row)

    # Strict disjointness checks
    grpo_base_ids = {base_id(r) for r in final_rows}
    grpo_pair_ids = {(r.get("metadata") or {}).get("pair_id") for r in final_rows} - {None, ""}
    grpo_docker_problems = {
        (r.get("metadata") or {}).get("problem")
        for r in final_rows
        if str(r["id"]).startswith("docker-")
    } - {None, ""}

    overlap_report = {}
    for path in HELD_OUT_FILES:
        h_rows = load_jsonl(path)
        h_ids = {base_id(r) for r in h_rows}
        h_pairs = {(r.get("metadata") or {}).get("pair_id") for r in h_rows} - {None, ""}
        h_probs = {
            (r.get("metadata") or {}).get("problem")
            for r in h_rows
            if str(r["id"]).startswith("docker-")
        } - {None, ""}
        id_ov = grpo_base_ids & h_ids
        pair_ov = grpo_pair_ids & h_pairs
        prob_ov = grpo_docker_problems & h_probs
        assert not id_ov, f"ID overlap with {path.name}: {len(id_ov)}"
        assert not pair_ov, f"pair_id overlap with {path.name}: {len(pair_ov)}"
        assert not prob_ov, f"Docker problem overlap with {path.name}: {prob_ov}"
        overlap_report[path.name] = {"id_overlap": 0, "pair_id_overlap": 0, "docker_problem_overlap": 0}

    sft_rows = load_jsonl(SFT_SOURCE)
    sft_ids = {base_id(r) for r in sft_rows}
    sft_pairs = {(r.get("metadata") or {}).get("pair_id") for r in sft_rows} - {None, ""}
    assert not (grpo_base_ids & sft_ids), f"ID overlap with SFT source pool: {len(grpo_base_ids & sft_ids)}"
    assert not (grpo_pair_ids & sft_pairs), f"pair_id overlap with SFT source pool: {len(grpo_pair_ids & sft_pairs)}"
    overlap_report[SFT_SOURCE.name] = {"id_overlap": 0, "pair_id_overlap": 0}

    if SFT_MANIFEST.exists():
        man = json.loads(SFT_MANIFEST.read_text(encoding="utf-8"))
        man_ids = set(man.get("kept_ids") or man.get("episode_ids") or [])
        assert not (grpo_base_ids & man_ids), f"ID overlap with SFT v6 manifest: {len(grpo_base_ids & man_ids)}"
        overlap_report[SFT_MANIFEST.name] = {"id_overlap": 0}

    # Verify unique output IDs
    out_ids = [r["id"] for r in final_rows]
    assert len(out_ids) == len(set(out_ids)), "Duplicate output IDs found"

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", encoding="utf-8") as fh:
        for r in final_rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    cat_counts = Counter()
    src_counts = Counter()
    arch_counts = Counter()
    for r in final_rows:
        ans = json.loads(r["answer"])
        cat = ans.get("category") or "clean"
        cat_counts[cat] += 1
        src = "docker" if str(r["id"]).startswith("docker-") else "synth"
        src_counts[f"{src}:{'flawed' if ans['flawed'] else 'clean'}"] += 1
        arch_counts[(r.get("metadata") or {}).get("archetype") or src] += 1

    stats = {
        "output_path": str(OUT),
        "source_path": str(SRC),
        "total_rows": len(final_rows),
        "unique_base_ids": len(grpo_base_ids),
        "clean_rows": len(out_clean),
        "flawed_rows": len(out_flawed),
        "dropped_raw_format_guideline_rows": len(dropped_raw_format),
        "weak_family_share_of_all": round(sum(cat_counts[k] for k in WEAK_FAMS) / len(final_rows), 4),
        "weak_family_share_of_flawed": round(sum(cat_counts[k] for k in WEAK_FAMS) / len(out_flawed), 4),
        "by_category": dict(sorted(cat_counts.items())),
        "by_source": dict(sorted(src_counts.items())),
        "by_archetype": dict(sorted(arch_counts.items())),
        "overlap_checks": overlap_report,
    }
    STATS_OUT.parent.mkdir(parents=True, exist_ok=True)
    STATS_OUT.write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
