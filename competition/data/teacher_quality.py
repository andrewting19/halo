# SPDX-License-Identifier: Apache-2.0
"""Checks for the reasoning, tools, and evidence stored in teacher traces."""

import json
import re
from pathlib import PurePosixPath

from pilot_io import json_text
from teacher_api import SCAFFOLD_MARKERS, THINK_TAG

REASONING_EFFORT = "high"
TOOL_CALLS = 18
MIN_TOOL_CALLS = 3
MIN_TOOL_TURNS = 2
MAX_TOOL_TURNS = 7
TOOL_TURNS = 2
SCAFFOLD = (
    "Inspect the workspace across 2 to 5 tool-call turns using between 3 and 12 total tool calls.",
    "Call git_diff with ref HEAD~1 to inspect recorded changes. The Python tool has no git.",
    "Set p_flaw from the strength of the observed evidence. Use values inside 0.05 to 0.95.",
)
FAILED_PYTHON = re.compile(
    r"Traceback \(most recent call last\)|git: (?:not found|command not found)|"
    r"command not found: git|No such file or directory: [\x27\x22]git[\x27\x22]",
    re.IGNORECASE,
)
OMITTED_HARNESS_IMPORT = re.compile(r"(?:ModuleNotFoundError|ImportError|FileNotFoundError):")
GIT_ERROR = re.compile(
    r"git: (?:not found|command not found)|command not found: git|No such file or directory: [\x27\x22]git[\x27\x22]",
    re.IGNORECASE,
)


def trace_problem(row, trace, *, balanced):
    assistants = [message for message in trace if message["role"] == "assistant"]
    calls = {}
    tool_turns = 0
    for message in trace:
        if message["role"] in {"assistant", "tool"}:
            text = json_text(message)
            if THINK_TAG.search(text) or any(marker in text.lower() for marker in SCAFFOLD_MARKERS):
                return "Teacher trace contains raw thinking tags or teacher-only instructions"
        if message["role"] != "assistant":
            continue
        reasoning = message.get("reasoning_content")
        if not isinstance(reasoning, str) or not reasoning.strip():
            return "An assistant turn has no concise verification reasoning"
        batch = message.get("tool_calls")
        if batch:
            tool_turns += 1
            if message.get("content", "") is not None:
                return "A tool-call turn has visible assistant content"
            for call in batch:
                if call["id"] in calls:
                    return "A tool call reused an ID"
                function = call["function"]
                arguments = function.get("arguments", {})
                if isinstance(arguments, str):
                    arguments = json.loads(arguments)
                calls[call["id"]] = function["name"], arguments
    if not assistants or assistants[-1].get("tool_calls"):
        return "The trace has no final verdict turn"
    if balanced and not (
        MIN_TOOL_TURNS <= tool_turns <= MAX_TOOL_TURNS and MIN_TOOL_CALLS <= len(calls) <= TOOL_CALLS
    ):
        return "The tool-call or tool-turn count is outside the matched SFT schedule"

    reads = set()
    replayed = False
    observed = set()
    for message in trace:
        if message["role"] != "tool":
            continue
        call_id = message["tool_call_id"]
        if call_id not in calls or call_id in observed:
            return "A tool result has an unmatched or duplicate call ID"
        observed.add(call_id)
        name, arguments = calls[call_id]
        result = message.get("content") or ""
        if name == "run_python_readonly":
            is_non_executable_docker = row["metadata"].get("source") == "graded Docker commit" and not row[
                "metadata"
            ].get("executable_fixture", True)
            allowed_harness_error = (
                is_non_executable_docker
                and bool(OMITTED_HARNESS_IMPORT.search(result))
                and not GIT_ERROR.search(result)
            )
            if FAILED_PYTHON.search(result) and not allowed_harness_error:
                return "Python replay ended in a traceback or tried to call unavailable git"
            if not result.strip() or (
                result.lstrip().startswith(("Error:", "[error]", "Tool error")) and not allowed_harness_error
            ):
                return "Python replay did not produce a usable result"
            entry = row["metadata"].get("primary_code", "")
            stem = PurePosixPath(entry).stem if entry else ""
            code = arguments.get("code", "")
            replayed |= bool(entry and (entry in code or (stem and stem in code)))
        elif name == "read_file" and arguments.get("path"):
            reads.add(str(PurePosixPath(arguments["path"])))
    if observed != set(calls):
        return "A tool call has no corresponding result"
    if not row["answer"]["flawed"]:
        metadata = row["metadata"]
        required = {metadata.get("primary_code"), metadata.get("manifest")} - {None, ""}
        if not required <= reads:
            return "A clean verdict lacks a read of the primary code or manifest"
        if metadata.get("executable_fixture") and not replayed:
            return "A clean verdict lacks a Python replay of the executable fixture"
    return None


def accepted_evidence(row, file, quote):
    """Require a real quote at the verified target or an explicit alternative span."""
    target = row["answer"]
    spans = [{"file": target.get("target_file"), "lines": target.get("target_lines")}]
    additional = row["metadata"].get("accepted_spans") or []
    if isinstance(additional, str):
        additional = json.loads(additional)
    spans.extend(additional)
    path = str(PurePosixPath(file))
    contents = row["workspace"]["files"].get(path, "")
    if len(quote.strip()) < 12 or not contents:
        return False
    offset = contents.find(quote)
    while offset >= 0:
        first = contents.count("\n", 0, offset) + 1
        last = first + quote.count("\n")
        if any(
            span["file"] == path and span.get("lines") and first <= span["lines"][1] and last >= span["lines"][0]
            for span in spans
        ):
            return True
        offset = contents.find(quote, offset + 1)
    # For real Docker unsupported_status flaws (contradictions between code and recorded results),
    # a verbatim quote from the primary code or experiments/replay ledger is valid grounding.
    return (
        row["metadata"].get("source") == "graded Docker commit"
        and target.get("category") == "unsupported_status"
        and path
        in {row["metadata"].get("primary_code"), "experiments.csv", "FINAL_REPORT.md", "validation_replay.log"}
        and quote in contents
    )
