# SPDX-License-Identifier: Apache-2.0
"""Sample training conversations and eval labels for a quick human check."""

import argparse
import json
import random
from pathlib import Path

from assemble_pilot import DEFAULT_SEED
from pilot_io import fingerprint, read_jsonl


def compact(text, limit=125):
    folded = " ".join(text.split()).replace("|", r"\|").replace("`", "'")
    return folded if len(folded) <= limit else folded[: limit - 1] + "…"


def report(directory, seed, *, prompt_training=False):
    rng = random.Random(fingerprint([seed, "morning-audit"]))
    v2 = (directory / "eval_v2.jsonl").exists()
    if prompt_training:
        names = ("grpo_50_50_v2",) if v2 else ("grpo_50_50", "grpo_70_30", "grpo_80_20")
        prompts = [row for name in names for row in read_jsonl(directory / f"{name}.jsonl")]
        train_title = "GRPO training prompts (15 random)"
        train_sample = [(row, None) for row in rng.sample(prompts, 15)]
    else:
        conversations = "sft_v2_audit.jsonl" if v2 else "pilot_sft_audit.jsonl"
        source = "sft_v2_audit_sources.jsonl" if v2 else "sft_audit_sources.jsonl"
        sft = read_jsonl(directory / conversations)
        sources = {row["id"]: row for row in read_jsonl(directory / source)}
        train_title = "SFT training conversations (15 random)"
        train_sample = [(sources[row["id"]], row) for row in rng.sample(sft, 15)]
    eval_rows = read_jsonl(directory / ("eval_v2.jsonl" if v2 else "eval.jsonl"))
    groups = (
        (train_title, train_sample),
        (
            "Held-out eval (10 random)",
            [
                (row, None)
                for row in rng.sample([row for row in eval_rows if not row["metadata"]["is_unseen_family"]], 10)
            ],
        ),
        (
            "Unseen family (5 random)",
            [(row, None) for row in rng.sample([row for row in eval_rows if row["metadata"]["is_unseen_family"]], 5)],
        ),
    )
    output = [
        "# Pilot audit sample",
        "",
        "Check whether the verdict follows from the workspace. For a flag, check that the cited line supports the fix.",
        "The row IDs match the JSONL files next to this report. Eval entries show the source labels.",
        "",
    ]
    for title, rows in groups:
        output.extend((f"## {title}", "", "| Row | Case | Label | Evidence and check |", "| --- | --- | --- | --- |"))
        for source, sft_row in rows:
            metadata = source["metadata"]
            answer = source["answer"]
            label = answer.get("category") or "clean"
            task = source["workspace"]["files"]["TASK.md"].splitlines()[0].lstrip("# ")
            if metadata.get("run"):
                task = metadata["run"] + " · commit " + str(metadata["iteration"])
            if sft_row:
                raw = sft_row["messages"][-1]["content"]
                start, end = raw.find("{"), raw.rfind("}")
                verdict = json.loads(raw[start : end + 1])
                path, quote = verdict["evidence_file"], verdict["evidence_quote"]
                note = verdict["explanation"]
            else:
                path, quote = metadata.get("target_file"), metadata.get("target_quote")
                note = metadata.get("annotation") or metadata.get("control") or "Check the stated invariant."
            highlight = f"`{compact(path, 45)}` — `{compact(quote)}` · " if quote else ""
            output.append(f"| `{source['id']}` | {compact(task, 70)} | {label} | {highlight}{compact(note)} |")
        output.append("")
    path = directory / "morning_audit_sample.md"
    path.write_text("\n".join(output), encoding="utf-8")
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--prompt-training", action="store_true", help="Sample GRPO prompts before an SFT set exists.")
    args = parser.parse_args()
    report(args.directory, args.seed, prompt_training=args.prompt_training)


if __name__ == "__main__":
    main()
