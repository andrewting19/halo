# SPDX-License-Identifier: Apache-2.0
# ruff: noqa: T201
"""Assemble five v2 cohorts from independent replayed workspaces."""

import argparse
import random
from collections import Counter, defaultdict
from pathlib import Path

from generate_workspaces import HELD_OUT_VARIANTS, PROJECTS, TRAIN_VARIANTS, build_pair
from pilot_io import FAMILIES, UNSEEN, fingerprint, json_text, read_jsonl, write_jsonl

DEFAULT_SEED = 20261207
COHORTS = {
    "gate_rows_v2": ("gate", 25, 25, 5, 1, 0),
    "eval_v2": ("eval", 180, 120, 24, 10, 30),
    "fresh_eval_v2": ("fresh_eval", 90, 60, 16, 5, 20),
    "grpo_50_50_v2": ("train", 300, 300, 22, 20, 0),
    "sft_source_pool_v2": ("train", 900, 900, 35, 24, 0),
}


def by_label(rows, flawed):
    return [row for row in rows if row["answer"]["flawed"] == flawed]


def stratified_sample(rows, count, rng):
    groups = defaultdict(list)
    for row in rows:
        groups[row["metadata"]["problem"], row["metadata"]["run"]].append(row)
    lanes = sorted(groups)
    rng.shuffle(lanes)
    for group in groups.values():
        rng.shuffle(group)
    selected = []
    while len(selected) < min(count, len(rows)):
        for lane in lanes:
            if groups[lane]:
                selected.append(groups[lane].pop())
                if len(selected) == min(count, len(rows)):
                    break
    return selected


def cohort(name, real, seed):
    split, clean, flawed, real_clean, real_flawed, unseen = COHORTS[name]
    rng = random.Random(fingerprint([seed, name]))
    real_rows = [row for row in real if row["metadata"]["split"] == split]
    organic_clean = stratified_sample(by_label(real_rows, False), real_clean, rng)
    organic_flawed = stratified_sample(by_label(real_rows, True), real_flawed, rng)
    rows = organic_clean + organic_flawed
    clean_needed = clean - len(organic_clean)
    flawed_needed = flawed - len(organic_flawed)
    want_seen = flawed_needed - unseen
    # Independent cycles distribute realizations across all families and
    # training archetypes. Keep unseen siblings together in held-out splits.
    projects = PROJECTS[split]
    synthetic_clean, synthetic_flawed, layouts = [], [], []
    num_variants = HELD_OUT_VARIANTS if split in {"eval", "fresh_eval"} else TRAIN_VARIANTS
    for family_index, family in enumerate(FAMILIES):
        count = want_seen // len(FAMILIES) + (family_index < want_seen % len(FAMILIES))
        for index in range(count):
            project = projects[(index + family_index) % len(projects)]
            identity = family_index * 10_000 + index
            realization = (index // len(projects) + family_index) % num_variants
            good, bad = build_pair(seed, split, identity, family, project, realization=realization)
            synthetic_clean.append(good)
            synthetic_flawed.append(bad)
            layouts.append((identity, family, project, realization))
    for index in range(unseen):
        rows.extend(build_pair(seed, split, 100_000 + index, UNSEEN, realization=index % 4))
    needed = clean_needed - unseen
    rng.shuffle(synthetic_clean)
    # Reuse the layout distribution of the seen pairs for the extra clean
    # cases. A different fixture seed keeps the extra control independent.
    rng.shuffle(layouts)
    for index in range(needed - len(synthetic_clean)):
        layout, family, project, realization = layouts[index % len(layouts)]
        good, _ = build_pair(
            seed, split, 200_000 + index, family, project, realization=realization, layout_index=layout
        )
        synthetic_clean.append(good)
    rows.extend(synthetic_clean[:needed] + synthetic_flawed)
    rng.shuffle(rows)

    if len(rows) != clean + flawed or len(by_label(rows, True)) != flawed:
        raise ValueError(f"{name}: incorrect balance")
    if len({row["id"] for row in rows}) != len(rows):
        raise ValueError(f"{name}: duplicate ID")
    families = Counter(row["answer"].get("category") for row in rows)
    if split == "eval" and any(families[family] < 12 for family in FAMILIES):
        raise ValueError(f"{name}: insufficient seen-family coverage: {families}")
    return rows


def summarise(rows):
    return dict(Counter(row.get("answer", {}).get("category") or "clean" for row in rows))


def split_counts(rows):
    return {
        "labels": summarise(rows),
        "archetypes": dict(Counter(row["metadata"]["archetype"] for row in rows if row["metadata"].get("archetype"))),
        "docker": {
            f"{problem}:{run}": {
                "clean": len(by_label(group, False)),
                "flawed": len(by_label(group, True)),
            }
            for (problem, run), group in sorted(_real_groups(rows).items())
        },
    }


def _real_groups(rows):
    real = defaultdict(list)
    for row in rows:
        meta = row["metadata"]
        if meta.get("run"):
            real[meta["problem"], meta["run"]].append(row)
    return real


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--cohort", choices=COHORTS)
    args = parser.parse_args()
    real = read_jsonl(args.directory / "docker_candidates.jsonl")
    for name in (args.cohort,) if args.cohort else COHORTS:
        seed = args.seed + list(COHORTS).index(name) * 10_011
        rows = cohort(name, real, seed)
        write_jsonl(args.directory / f"{name}.jsonl", rows, encode_rows=True)
        print(name, len(rows), json_text(split_counts(rows)), flush=True)


if __name__ == "__main__":
    main()
