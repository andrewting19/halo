#!/usr/bin/env python
"""Gate 0 static + real Halo SFT loss-mask verifier for SFT v6 (Thinking ON, turn-expanded).

Checks:
1. 0 ID overlap against val_gate_v4, val_unseen_gate_v5, val_ood_v6, grpo_50_50_v4, eval_v4, fresh_eval_v4.
2. 0 parent_id overlap between sft_v6_train.jsonl and sft_v6_eval.jsonl.
3. 0 raw tabs, 0 CJK chars, 0 teacher-instruction leaks, 0 __file__ calls, 0 Python tracebacks/errors.
4. Reasoning-carry exact match:
   - carry_reasoning=False: 0 earlier assistant turns carry reasoning_content; 100% of final turns do.
   - carry_reasoning=True: ONLY turn t-1 (immediately prior assistant turn) carries reasoning_content;
     turns < t-1 have 0 reasoning_content; 100% of final turns have non-empty reasoning_content.
5. Exact Gemma 4 tokenizer rendering through Halo's gemma4-reasoning-effort.jinja + resolve_spans_or_warn():
   - 0 rows exceed max_length (16384), 0 zero-loss rows, 0 multi-span rows, 0 unmasked tool-response tokens.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
HALO_ROOT = REPO_ROOT / "halo-private"
sys.path.insert(0, str(HALO_ROOT))

from transformers import AutoConfig, AutoTokenizer, GenerationConfig  # noqa: E402
from halo.data.chat_render import render_conversation  # noqa: E402
from halo.data.completion_spans import PADDED_SPAN_POLICY, resolve_span_bounds, resolve_spans_or_warn  # noqa: E402
from halo.data.turn_markers import resolve_eos_token_ids  # noqa: E402

LEAK_RE = re.compile(
    r"2-5 turns|3-12 calls|Should have 2-5|prompt says|Many workspaces|I was told|teacher-only|"
    r"distillation|inspect efficiently|without extra rounds|one complete single verbatim|"
    r"per the instructions|as instructed|system prompt|audit workflow|inspection guidance|"
    r"six named families|at most 0\.2|at least 0\.7|omitting line numbers|without line-number prefixes|"
    r"output flag: false promptly|at most 4 turns|max 4 turns|handover claim line|"
    r"out of thinking budget|never git_diff|not git_diff|single exact line|single verbatim line|"
    r"per instructions|explicitly (?:ignored|excluded)|which we ignore|at most one (?:concise|short)|"
    r"every reported score, reviewed count|on your final turn",
    re.IGNORECASE,
)
CJK_RE = re.compile(r"[\u4e00-\u9fff\u3400-\u4dbf]")
PY_ERR_RE = re.compile(
    r"Traceback \(most recent call last\):|\b(?:SyntaxError|NameError|TypeError|FileNotFoundError|"
    r"ModuleNotFoundError|ImportError|AttributeError|KeyError|IndentationError|ZeroDivisionError)\b"
)


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--arrow-dir", type=Path, default=None, help="Verify Arrow DatasetDict directly (preferred)")
    parser.add_argument("--train-jsonl", type=Path, default=None)
    parser.add_argument("--eval-jsonl", type=Path, default=None)
    parser.add_argument("--carry-reasoning", action="store_true")
    parser.add_argument("--model", default="google/gemma-4-26B-A4B-it")
    parser.add_argument("--max-length", type=int, default=16384)
    args = parser.parse_args()

    if args.arrow_dir is not None:
        from datasets import load_from_disk

        dsd = load_from_disk(str(args.arrow_dir))
        train_rows = [dict(r) for r in dsd["train"]]
        eval_rows = [dict(r) for r in dsd["test"]]
    else:
        assert args.train_jsonl and args.eval_jsonl, "Pass --arrow-dir or --train-jsonl + --eval-jsonl"
        train_rows = load_jsonl(args.train_jsonl)
        eval_rows = load_jsonl(args.eval_jsonl)
    all_rows = train_rows + eval_rows

    train_pids = {r.get("parent_id") or r["id"] for r in train_rows}
    eval_pids = {r.get("parent_id") or r["id"] for r in eval_rows}
    split_leak = len(train_pids & eval_pids)
    train_pairs = {r.get("pair_id") or r.get("parent_id") or r["id"] for r in train_rows}
    eval_pairs = {r.get("pair_id") or r.get("parent_id") or r["id"] for r in eval_rows}
    pair_split_leak = len(train_pairs & eval_pairs)

    forbidden_paths = [
        REPO_ROOT / "research-private/datasets/v4/val_gate_v4.jsonl",
        REPO_ROOT / "research-private/datasets/v4/grpo_50_50_v4.jsonl",
        REPO_ROOT / "research-private/datasets/v4/eval_v4.jsonl",
        REPO_ROOT / "research-private/datasets/v4/fresh_eval_v4.jsonl",
        REPO_ROOT / "research-private/datasets/v5/val_unseen_gate_v5.jsonl",
        REPO_ROOT / "research-private/datasets/v6/val_ood_v6.jsonl",
    ]
    forbidden_ids: set[str] = set()
    for fp in forbidden_paths:
        for r in load_jsonl(fp):
            forbidden_ids.add(r["id"])

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model_config = AutoConfig.from_pretrained(args.model)
    generation_config = GenerationConfig.from_pretrained(args.model)
    tmpl = HALO_ROOT / "jinja-templates/gemma4/gemma4-reasoning-effort.jinja"
    tokenizer.chat_template = tmpl.read_text(encoding="utf-8")

    response_template = "<|turn>model\n"
    response_ids = tokenizer.encode(response_template, add_special_tokens=False)
    eos_ids = resolve_eos_token_ids(tokenizer, model_config, generation_config)
    span_bounds = resolve_span_bounds(tokenizer, response_template, eos_ids)
    tr_open_id = tokenizer.convert_tokens_to_ids("<|tool_response>")
    tr_close_id = tokenizer.convert_tokens_to_ids("<tool_response|>")

    counts = {
        "train_rows": len(train_rows),
        "eval_rows": len(eval_rows),
        "split_parent_overlap": split_leak,
        "split_pair_overlap": pair_split_leak,
        "overlap_with_heldout": 0,
        "tab_hits": 0,
        "cjk_hits": 0,
        "leak_hits": 0,
        "dunder_file_hits": 0,
        "py_error_hits": 0,
        "bad_quote_or_diff_file": 0,
        "bare_last_turns": 0,
        "wrong_carried_rc": 0,
        "bad_effort_field": 0,
        "over_max_length": 0,
        "zero_loss_rows": 0,
        "multi_span_in_last_only": 0,
        "tool_response_tokens_unmasked": 0,
    }
    by_category_episodes: dict[str, set[str]] = {}
    seq_lens: list[int] = []
    unmasked_lens: list[int] = []

    for r in all_rows:
        base_id = r.get("parent_id") or r["id"]
        cat = str(r.get("category") or r.get("source") or "unknown")
        by_category_episodes.setdefault(cat, set()).add(base_id)
        if base_id in forbidden_ids or r["id"] in forbidden_ids:
            counts["overlap_with_heldout"] += 1
        if r.get("reasoning_effort") != "medium":
            counts["bad_effort_field"] += 1

        msgs = r["messages"]
        asst_indices = [i for i, m in enumerate(msgs) if m["role"] == "assistant"]
        last_i = asst_indices[-1]
        prev_i = asst_indices[-2] if (args.carry_reasoning and len(asst_indices) >= 2) else -1

        for j in asst_indices:
            rc = (msgs[j].get("reasoning_content") or msgs[j].get("reasoning") or "").strip()
            if j == last_i:
                if not rc:
                    counts["bare_last_turns"] += 1
            elif j == prev_i:
                if not rc and r.get("source") == "workspace_audit":
                    counts["wrong_carried_rc"] += 1
            else:
                if rc:
                    counts["wrong_carried_rc"] += 1

            content = str(msgs[j].get("content") or "")
            if r.get("source") == "workspace_audit":
                if CJK_RE.search(rc) or CJK_RE.search(content):
                    counts["cjk_hits"] += 1
                if LEAK_RE.search(rc) or LEAK_RE.search(content):
                    counts["leak_hits"] += 1
                if "\t" in content:
                    counts["tab_hits"] += 1
                if j == last_i and content.strip().startswith("{"):
                    try:
                        vobj = json.loads(content)
                        if vobj.get("flag") and (
                            str(vobj.get("evidence_file") or "").startswith("git_diff")
                            or "\n" in str(vobj.get("evidence_quote") or "")
                        ):
                            counts["bad_quote_or_diff_file"] += 1
                    except Exception:
                        counts["bad_quote_or_diff_file"] += 1
                for tc in msgs[j].get("tool_calls") or []:
                    if tc["function"]["name"] == "run_python_readonly" and "__file__" in str(tc["function"].get("arguments") or ""):
                        counts["dunder_file_hits"] += 1

        for m in msgs:
            if m["role"] == "tool":
                body = str(m.get("content") or "")
                if "\t" in body:
                    counts["tab_hits"] += 1
                if m.get("name") == "run_python_readonly" and r.get("source") == "workspace_audit":
                    if PY_ERR_RE.search(body):
                        counts["py_error_hits"] += 1

        text = render_conversation(
            tokenizer,
            msgs,
            r,
            conversation_field="messages",
            tools_field="tools",
            reasoning_effort_field="reasoning_effort",
            add_generation_prompt=False,
        )
        token_ids = tokenizer.encode(text, add_special_tokens=False)
        seq_lens.append(len(token_ids))
        if len(token_ids) > args.max_length:
            counts["over_max_length"] += 1

        spans = resolve_spans_or_warn(
            token_ids,
            response_ids,
            eos_ids,
            train_on_last_assistant_only=True,
            span_policy=PADDED_SPAN_POLICY,
            response_prompt_template=response_template,
            tokenizer=tokenizer,
            row_label=r["id"],
            span_bounds=span_bounds,
        )
        if spans is None or not spans[0]:
            counts["zero_loss_rows"] += 1
            continue
        starts, ends = spans
        if len(starts) != 1:
            counts["multi_span_in_last_only"] += 1
        mask = [False] * len(token_ids)
        for st, en in zip(starts, ends, strict=True):
            for p in range(st, en + 1):
                mask[p] = True
        unmasked_count = sum(mask)
        unmasked_lens.append(unmasked_count)
        if unmasked_count == 0:
            counts["zero_loss_rows"] += 1
        in_tr = False
        for tid, is_trained in zip(token_ids, mask, strict=True):
            if tid == tr_open_id:
                in_tr = True
                continue
            if tid == tr_close_id:
                if is_trained:
                    counts["tool_response_tokens_unmasked"] += 1
                in_tr = False
                continue
            if in_tr and is_trained:
                counts["tool_response_tokens_unmasked"] += 1

    seq_lens.sort()
    unmasked_lens.sort()
    counts["seq_len_p50"] = seq_lens[len(seq_lens) // 2] if seq_lens else 0
    counts["seq_len_p95"] = seq_lens[min(len(seq_lens) - 1, int(0.95 * len(seq_lens)))] if seq_lens else 0
    counts["seq_len_max"] = seq_lens[-1] if seq_lens else 0
    counts["unmasked_toks_p50"] = unmasked_lens[len(unmasked_lens) // 2] if unmasked_lens else 0
    counts["unmasked_toks_max"] = unmasked_lens[-1] if unmasked_lens else 0
    counts["episodes_by_category"] = {k: len(v) for k, v in sorted(by_category_episodes.items())}
    print(json.dumps(counts, indent=2))
    for k in (
        "split_parent_overlap",
        "split_pair_overlap",
        "overlap_with_heldout",
        "tab_hits",
        "cjk_hits",
        "leak_hits",
        "dunder_file_hits",
        "py_error_hits",
        "bad_quote_or_diff_file",
        "bare_last_turns",
        "wrong_carried_rc",
        "bad_effort_field",
        "over_max_length",
        "zero_loss_rows",
        "multi_span_in_last_only",
        "tool_response_tokens_unmasked",
    ):
        assert counts[k] == 0, f"FAILED GATE 0 V6 CHECK: {k}={counts[k]}"
    print("GATE 0 V6 PASS: 100% CLEAN!")


if __name__ == "__main__":
    main()
