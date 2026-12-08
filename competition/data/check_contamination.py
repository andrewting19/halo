# SPDX-License-Identifier: Apache-2.0
# ruff: noqa: T201 — command-line result and progress output
"""Check exact identity, split lineage, and exhaustive token 5-gram Jaccard overlap."""

import argparse
import re
from pathlib import Path

from pilot_io import UNSEEN, fingerprint, json_text, read_jsonl, write_jsonl

TOKEN = re.compile(r"[a-z_][a-z_0-9]*|[0-9]+(?:\.[0-9]+)?|[^\s]", re.IGNORECASE)
PATCH_NAMES = ("git_diff.patch",)
THRESHOLD = 0.75


def normalized_tokens(text):
    return [re.sub(r"\d+(?:\.\d+)?", "#", token.lower()) for token in TOKEN.findall(text)]


def shingles(row):
    if "workspace" in row:
        parts = [text for name, text in sorted(row["workspace"]["files"].items()) if name not in PATCH_NAMES]
    else:
        parts = [message.get("content") or "" for message in row["messages"]]
    tokens = [normalized_tokens(part) for part in parts]
    return {tuple(words[index : index + 5]) for words in tokens for index in range(len(words) - 4)}


def contents(row):
    if "workspace" in row:
        return {name: text for name, text in row["workspace"]["files"].items() if name not in PATCH_NAMES}
    return row["messages"]


def lineage(row):
    metadata = row.get("metadata", {})
    keys = ("problem", "run", "commit", "pair_id", "generator_split")
    return {(key, metadata[key]) for key in keys if metadata.get(key) is not None}


def compare(train, evaluation):
    train_exact = {}
    train_lineage = set()
    for row in train:
        train_exact.setdefault(fingerprint(contents(row)), []).append(row["id"])
        train_lineage.update(lineage(row))
    train_tokens = [(row["id"], shingles(row)) for row in train]
    exact, near, shared_lineage = [], [], set()
    comparisons = 0
    worst = (0, None, None)
    for test in evaluation:
        matches = train_exact.get(fingerprint(contents(test)), [])
        exact.extend((identity, test["id"]) for identity in matches)
        shared_lineage.update(train_lineage & lineage(test))
        right = shingles(test)
        for identity, left in train_tokens:
            if not left or not right:
                continue
            comparisons += 1
            # Sizes bound Jaccard. A pair below the current maximum cannot
            # change the maximum or cross the near-duplicate threshold.
            if min(len(left), len(right)) / max(len(left), len(right)) < min(THRESHOLD, worst[0]):
                continue
            common = len(left & right)
            similarity = common / (len(left) + len(right) - common)
            if similarity > worst[0]:
                worst = (similarity, identity, test["id"])
            if similarity >= THRESHOLD:
                near.append((identity, test["id"], similarity))
    test_overlap = {test for _, test in exact} | {test for _, test, _ in near}
    return {
        "train_rows": len(train),
        "eval_rows": len(evaluation),
        "pairs": comparisons,
        "exact_matches": len(exact),
        "near_matches": len(near),
        "overlapping_eval_rows": len(test_overlap),
        "overlap_rate": len(test_overlap) / len(evaluation),
        "max_jaccard": worst[0],
        "max_jaccard_pair": list(worst[1:]),
        "exact_examples": exact[:20],
        "near_examples": near[:20],
        "shared_lineage": sorted(shared_lineage),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", required=True, type=Path)
    parser.add_argument("--prompts-only", action="store_true", help="Check GRPO prompts before distillation.")
    args = parser.parse_args()
    names = ["grpo_50_50", "grpo_70_30", "grpo_80_20"]
    if (args.directory / "replay.jsonl").exists():
        names.append("replay")
    if not args.prompts_only:
        names += ["sft_audit_sources"]
        sft = read_jsonl(args.directory / "pilot_sft_audit.jsonl")
        sources = read_jsonl(args.directory / "sft_audit_sources.jsonl")
        if len(sft) != 500 or {row["id"] for row in sft} != {row["id"] for row in sources}:
            raise ValueError("SFT sources must cover the 500 audited training conversations")
    all_train = [row for name in names for row in read_jsonl(args.directory / (name + ".jsonl"))]
    if any(
        row.get("answer", {}).get("category") == UNSEEN or row.get("metadata", {}).get("is_unseen_family")
        for row in all_train
    ):
        raise ValueError("unseen family found in training")
    # Real commits may be reused between SFT and GRPO. Check each unique source once.
    train = list({row["id"]: row for row in all_train}.values())
    eval_rows = read_jsonl(args.directory / "eval.jsonl")
    fresh_rows = read_jsonl(args.directory / "fresh_eval.jsonl")
    results = {
        "train_vs_eval": compare(train, eval_rows),
        "train_vs_fresh_eval": compare(train, fresh_rows),
        "eval_vs_fresh_eval": compare(eval_rows, fresh_rows),
        "threshold": THRESHOLD,
        "ngram_size": 5,
        "training_artifacts": len(all_train),
        "unique_training_sources": len(train),
        "unseen_in_train": 0,
    }
    comparisons = [value for value in results.values() if isinstance(value, dict)]
    results["passed"] = all(not r["overlapping_eval_rows"] and not r["shared_lineage"] for r in comparisons)
    write_jsonl(
        args.directory / ("contamination_prompts.jsonl" if args.prompts_only else "contamination.jsonl"), [results]
    )
    print(json_text(results))
    return 0 if results["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
