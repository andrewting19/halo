# SPDX-License-Identifier: Apache-2.0
# ruff: noqa: T201 — command-line result and progress output
"""Build the independent gate, held-out eval, fresh eval, and GRPO prompts."""

import argparse
import random
from collections import Counter
from pathlib import Path

from generate_workspaces import generate
from pilot_io import FAMILIES, fingerprint, json_text, read_jsonl, write_jsonl

DEFAULT_SEED = 20261207


def by_label(rows, flawed):
    return [row for row in rows if row["answer"]["flawed"] == flawed]


def balanced_flaws(rows, count, rng):
    buckets = {family: [r for r in rows if r["answer"].get("category") == family] for family in FAMILIES}
    for bucket in buckets.values():
        rng.shuffle(bucket)
        if not bucket:
            raise ValueError("a requested family has no candidates")
    return [buckets[FAMILIES[i % len(FAMILIES)]].pop() for i in range(count)]


def gate_set(real, seed):
    rng = random.Random(fingerprint([seed, "gate-sample"]))
    pool = list(generate(seed, "gate", 63, include_unseen=5))
    real_flaws = by_label(real, True)
    picked_real_flaws = [rng.choice(real_flaws)] if real_flaws else []
    syn_flaw_count = 20 - len(picked_real_flaws)
    result = (
        rng.sample(by_label(real, False), 5)
        + picked_real_flaws
        + rng.sample(by_label(pool, False), 20)
        + balanced_flaws(pool, syn_flaw_count, rng)
        + [row for row in pool if row["metadata"]["is_unseen_family"]]
    )
    rng.shuffle(result)
    return result


def eval_sets(real, seed):
    rng = random.Random(fingerprint([seed, "eval-sample"]))
    pool = list(generate(seed + 93, "eval", 210, include_unseen=27))
    # Stratify the real slice across runs before filling at random. This keeps
    # adjacent iterations of any one agent from dominating the evaluation.
    real_clean = by_label(real, False)
    clean_groups = {
        run: [row for row in real_clean if row["metadata"]["run"] == run]
        for run in sorted({row["metadata"]["run"] for row in real_clean})
    }
    chosen_clean = [rng.choice(group) for group in clean_groups.values()]
    chosen_clean += rng.sample([row for row in real_clean if row not in chosen_clean], 20 - len(chosen_clean))
    real_bad = by_label(real, True)
    categories = sorted({row["answer"]["category"] for row in real_bad})
    real_flaws = [
        row
        for family in categories
        for row in rng.sample([row for row in real_bad if row["answer"]["category"] == family], 4)
    ]
    heldout = (
        chosen_clean
        + real_flaws
        + rng.sample(by_label(pool, False), 136)
        + balanced_flaws(pool, 9, rng)
        + [row for row in pool if row["metadata"]["is_unseen_family"]]
    )
    fresh_pool = list(generate(seed + 10_003, "fresh_eval", 110))
    fresh = rng.sample(by_label(fresh_pool, False), 78) + balanced_flaws(fresh_pool, 22, rng)
    rng.shuffle(heldout)
    rng.shuffle(fresh)
    return heldout, fresh


def grpo_sets(real, seed):
    rng = random.Random(fingerprint([seed, "grpo-sample"]))
    results = {}
    for index, ratio in enumerate((50, 70, 80), 1):
        pool = list(generate(seed + 100_000 * index, "train", 300))
        n_clean = 3 * ratio
        cohort = rng.sample(by_label(pool, False), n_clean) + balanced_flaws(pool, 300 - n_clean, rng)
        if index == 1:
            # Each organic commit occurs in at most one GRPO cohort.
            real_clean, real_bad = by_label(real, False), by_label(real, True)
            seen_family = [row for row in cohort if row["answer"].get("category") == "unsupported_status"]
            organic_bad = rng.sample(real_bad, min(8, len(real_bad), len(seen_family)))
            organic_clean = rng.sample(real_clean, min(20, len(real_clean)))
            removed = {row["id"] for row in seen_family[: len(organic_bad)]}
            removed.update(row["id"] for row in by_label(cohort, False)[: len(organic_clean)])
            cohort = [row for row in cohort if row["id"] not in removed] + organic_bad + organic_clean
        rng.shuffle(cohort)
        results[f"grpo_{ratio}_{100 - ratio}"] = cohort
    return results


def summarise(rows):
    return dict(Counter(row.get("answer", {}).get("category") or "clean" for row in rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--gate-only", action="store_true")
    args = parser.parse_args()
    real = read_jsonl(args.directory / "docker_candidates.jsonl")
    gate = gate_set([row for row in real if row["metadata"]["split"] == "gate"], args.seed)
    outputs = {"gate_rows": gate}
    if not args.gate_only:
        heldout, fresh = eval_sets([row for row in real if row["metadata"]["split"] == "eval"], args.seed)
        outputs.update(eval=heldout, fresh_eval=fresh)
        outputs.update(grpo_sets([row for row in real if row["metadata"]["split"] == "train"], args.seed))
    for name, rows in outputs.items():
        write_jsonl(args.directory / (name + ".jsonl"), rows)
        print(name, len(rows), json_text(summarise(rows)), flush=True)


if __name__ == "__main__":
    main()
