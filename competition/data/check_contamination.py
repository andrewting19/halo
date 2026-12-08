# SPDX-License-Identifier: Apache-2.0
# ruff: noqa: T201 — command-line result and progress output
"""Check exact identity, split lineage, and exhaustive token 5-gram Jaccard overlap."""

import argparse
import re
from pathlib import Path

from pilot_io import UNSEEN, decode_row, fingerprint, json_text, read_jsonl, write_jsonl

TOKEN = re.compile(r"[a-z_][a-z_0-9]*|[0-9]+(?:\.[0-9]+)?|[^\s]", re.IGNORECASE)
THRESHOLD = 0.75


def normalized_tokens(text):
    return [re.sub(r"\d+(?:\.\d+)?", "#", token.lower()) for token in TOKEN.findall(text)]


def contents(row):
    row = decode_row(row)
    if "workspace" not in row:
        return row["messages"]
    workspace = row["workspace"]
    diffs = list(workspace.get("diffs", {}).values())
    legacy = workspace.get("git_diff")
    if isinstance(legacy, dict):
        diffs.extend(legacy.values())
    elif isinstance(legacy, str):
        diffs.append(legacy)
    return {"files": workspace["files"], "patches": sorted(set(diffs))}


def shingles(row):
    observed = contents(row)
    if "workspace" in row:
        parts = [*observed["files"].values(), *observed["patches"]]
    else:
        parts = [message.get("content") or "" for message in observed]
    tokens = [normalized_tokens(part) for part in parts]
    return {hash(tuple(words[index : index + 5])) for words in tokens for index in range(len(words) - 4)}


def lineage(row):
    metadata = row.get("metadata", {})
    keys = ("archetype", "problem", "run", "commit", "pair_id", "generator_split")
    return {(key, metadata[key]) for key in keys if metadata.get(key)}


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


def check_splits(directory, *, prompts_only):
    names = ["grpo_50_50_v2", "sft_source_pool_v2", "gate_rows_v2"]
    all_train = [row for name in names for row in read_jsonl(directory / f"{name}.jsonl")]
    if any(row["answer"].get("category") == UNSEEN or row["metadata"].get("unseen_twin") for row in all_train):
        raise ValueError("held-out family found in a training or gate row")
    train = list({row["id"]: row for row in all_train}.values())
    if not prompts_only:
        sft = read_jsonl(directory / "sft_v2_audit.jsonl")
        sources = read_jsonl(directory / "sft_v2_audit_sources.jsonl")
        if {row["id"] for row in sft} != {row["id"] for row in sources}:
            raise ValueError("SFT sources must cover exactly the audit conversations")
        train_ids = {candidate["id"] for candidate in train}
        if any(row["id"] not in train_ids for row in sources):
            raise ValueError("distillation selected a case outside the source pool")
        train.extend(read_jsonl(directory / "replay.jsonl"))
    evaluation = read_jsonl(directory / "eval_v2.jsonl")
    fresh = read_jsonl(directory / "fresh_eval_v2.jsonl")
    report = {
        "train_gate_vs_eval": compare(train, evaluation),
        "train_gate_vs_fresh": compare(train, fresh),
        "eval_vs_fresh": compare(evaluation, fresh),
    }
    report["passed"] = all(
        not entry["shared_lineage"] and not entry["exact_matches"] and not entry["near_matches"]
        for entry in report.values()
    )
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", required=True, type=Path)
    parser.add_argument("--prompts-only", action="store_true", help="Check prompt splits before distillation.")
    args = parser.parse_args()
    report = check_splits(args.directory, prompts_only=args.prompts_only)
    name = "contamination_prompts" if args.prompts_only else "contamination"
    write_jsonl(args.directory / f"{name}.jsonl", [report])
    print(json_text(report), flush=True)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
