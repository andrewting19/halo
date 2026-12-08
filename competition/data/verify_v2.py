# SPDX-License-Identifier: Apache-2.0
# ruff: noqa: E402, T201
"""Verify the five raw Arrow exports and the Gemma 4 token prefixes offline."""

import argparse
import sys
from pathlib import Path

from assemble_pilot import COHORTS, split_counts
from datasets import Dataset, load_dataset
from pilot_io import decode_row, json_text, write_jsonl
from teacher_distill import DockerPython, clean_conversation
from test_pilot import trace_fixture
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from halo.data.chat_render import render_conversation, render_generation_prompt, tokenize_rendered
from halo.environments.tasks.audit.verdict import parse_audit_label
from halo.environments.tasks.audit.workspace_audit import WorkspaceAuditEnvironment


def has_null(value):
    if isinstance(value, dict):
        return any(has_null(item) for item in value.values())
    if isinstance(value, list):
        return any(has_null(item) for item in value)
    return value is None


def check_arrow(path):
    dataset = load_dataset("json", data_files=str(path), split="train")
    bad = []
    rows = []
    for raw in dataset:
        row = decode_row(raw)
        label = parse_audit_label(row["answer"])
        if (
            has_null(raw)
            or has_null(row["workspace"])
            or has_null(row["answer"])
            or not isinstance(raw["workspace"], str)
            or not isinstance(raw["answer"], str)
            or not isinstance(raw["is_unseen_family"], bool)
            or raw["is_unseen_family"] != label.is_unseen_family
            or raw["reasoning_effort"] != "high"
        ):
            bad.append(raw["id"])
        rows.append(row)
    return rows, {"n": len(dataset), "rows_with_null_or_invalid_schema": len(bad), "examples": bad[:10]}


def prefixes(tokenizer, env, rows):
    mismatches = []
    total = 0
    tools = env.get_tools_schema()
    # No paid responses exist in the source pool. These scripted turns use
    # the real case prompt and tool schema. Compare the Arrow-decoded SFT
    # messages against the same history as the inference runner submits it.
    conversations = [
        clean_conversation(
            row,
            [
                {"role": "system", "content": env.system_prompt},
                {"role": "user", "content": row["prompt"]},
                *trace_fixture(row),
            ],
        )
        for row in rows
    ]
    corpus = Dataset.from_list(
        [
            {"messages": messages, "tools": json_text(tools), "reasoning_effort": row["reasoning_effort"]}
            for messages, row in zip(conversations, rows, strict=True)
        ]
    )
    for sft, messages, row in zip(corpus, conversations, rows, strict=True):
        train = render_conversation(
            tokenizer,
            sft["messages"],
            sft,
            conversation_field="messages",
            tools_field="tools",
            reasoning_effort_field="reasoning_effort",
            interleaved_thinking=True,
        )
        train_tokens = tokenize_rendered(tokenizer, train, truncation=False, padding=False)["input_ids"]
        for index, message in enumerate(messages):
            if message["role"] != "assistant":
                continue
            serving = render_generation_prompt(
                tokenizer,
                messages[:index],
                tools=tools,
                reasoning_effort="high",
                enable_thinking=True,
            )
            seen = tokenize_rendered(tokenizer, serving, for_generation=True, truncation=False, padding=False)
            prompt_tokens = seen["input_ids"]
            total += 1
            if not train.startswith(serving) or train_tokens[: len(prompt_tokens)] != prompt_tokens:
                mismatches.append({"id": row["id"], "turn": index})
    return {"prefixes": total, "mismatches": len(mismatches), "examples": mismatches[:10]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", required=True, type=Path)
    parser.add_argument("--model", default="google/gemma-4-E4B-it")
    args = parser.parse_args()
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    tokenizer.chat_template = (ROOT / "jinja-templates/gemma4/gemma4-reasoning-effort.jinja").read_text()
    env = WorkspaceAuditEnvironment(sandbox=DockerPython("python:3.12-slim"))
    report = {}
    try:
        for name in COHORTS:
            rows, arrow = check_arrow(args.directory / f"{name}.jsonl")
            report[name] = {"arrow": arrow, "gemma4": prefixes(tokenizer, env, rows), **split_counts(rows)}
            print(name, json_text(report[name]), flush=True)
    finally:
        env.close()
    passed = all(
        not result["arrow"]["rows_with_null_or_invalid_schema"] and not result["gemma4"]["mismatches"]
        for result in report.values()
    )
    write_jsonl(args.directory / "verification_v2.jsonl", [{"cohorts": report, "passed": passed}])
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
