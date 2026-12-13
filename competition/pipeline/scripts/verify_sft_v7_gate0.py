#!/usr/bin/env python3
"""Gate 0 static + real Halo Gemma 4 loss-mask verifier for SFT v7 (keep-all-thinking).

Verifies BOTH 1-row whole-conversation (train_on_last_assistant_only=False) AND turn-expanded
(train_on_last_assistant_only=True) Arrow DatasetDicts:
1. 0 ID overlap and 0 pair_id overlap against eval_v4, fresh_eval_v4, val_gate_v4, val_unseen_gate_v5,
   val_ood_v6, grpo_50_50_v4, grpo_50_50_v6.
2. 0 parent_id and 0 pair_id overlap between train and test splits.
3. 0 double quotes inside explanation or corrective_action on every verdict (preserving verbatim evidence_quote).
4. 0 tabs, 0 CJK, 0 teacher leaks, 0 'out of thinking budget', 0 __file__ or </code>, 0 Python errors.
5. 100% keep-all-thinking: EVERY assistant turn carries non-empty reasoning_content.
6. Real Gemma 4 tokenizer + Halo resolve_spans_or_warn():
   - 0 rows over max_length (16384), 0 zero-loss rows, 0 unmasked <|tool_response> tokens,
   - exact expected span count (1 for last_only=True, N_assistant_turns for last_only=False).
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

from datasets import load_from_disk  # noqa: E402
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
META_LEAK_RE = re.compile(
    r"\bKimi\b|\bseeded\b(?! by)|\bplanted\b|generated (?:audit|task|repo|bug|benchmark|patch|workspace|flaw|code)|"
    r"synthetic (?:benchmark|task|repo|audit|workspace)|\bsynthetic\b|benchmark(?! harness)|"
    r"these (?:audit(?:ing)? )?tasks|hidden (?:flaw|mutation)s?|"
    r"they (?:seeded|expect|inserted|planted|likely create|hide|want|often)|"
    r"sanitized|intended (?:flaw|challenge|bug|answer|trap|issue)|"
    r"likely (?:the )?intended|flaw they want|designed (?:with|to test|audit|as a)|"
    r"expected (?:answer|flag)|(?:token|huge|ample|lots) budget|budget huge|"
    r"explicit no-op lines|no-op lines?|signal integrity|"
    r"\btraps?\b|\bmutations?\b|\binjected\b|(?:intentional|deliberate)\s+(?:bug|flaw|error|issue|defect|violation)|"
    r"audit(?:ing)?\s+(?:tasks?|challenges?|problems?|exercises?)|trick\s+(?:question|task|case)|"
    r"red\s+herring|\bdecoy\b|evaluation\s+task|audit\s+benchmark",
    re.IGNORECASE,
)
CJK_RE = re.compile(r"[\u4e00-\u9fff\u3400-\u4dbf]")
PY_ERR_RE = re.compile(
    r"Traceback \(most recent call last\):|\b(?:SyntaxError|NameError|TypeError|FileNotFoundError|"
    r"ModuleNotFoundError|ImportError|AttributeError|KeyError|IndentationError|ZeroDivisionError|CalledProcessError)\b|"
    r"fatal: not a git repository|not a git repository|returncode=[1-9]",
    re.IGNORECASE,
)


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--arrow-dir", type=Path, required=True)
    parser.add_argument("--last-only", action="store_true", help="Verify with train_on_last_assistant_only=True")
    parser.add_argument("--model", default="google/gemma-4-26B-A4B-it")
    parser.add_argument("--max-length", type=int, default=16384)
    parser.add_argument("--grpo-pool", type=Path, default=None, help="If set, check RL disjointness against this GRPO JSONL instead of v4/v6 GRPO pools.")
    parser.add_argument("--allow-multiline-quote", action="store_true", help="Allow clean verbatim multi-line evidence_quote (<=6 lines, <=400 chars, no diff headers).")
    args = parser.parse_args()

    dsd = load_from_disk(str(args.arrow_dir))
    train_rows = [dict(r) for r in dsd["train"]]
    eval_rows = [dict(r) for r in dsd["test"]]
    all_rows = train_rows + eval_rows

    train_pids = {r.get("parent_id") or r["id"] for r in train_rows}
    eval_pids = {r.get("parent_id") or r["id"] for r in eval_rows}
    train_pairs = {r.get("pair_id") or r.get("parent_id") or r["id"] for r in train_rows}
    eval_pairs = {r.get("pair_id") or r.get("parent_id") or r["id"] for r in eval_rows}

    forbidden_paths = [
        REPO_ROOT / "research-private/datasets/v4/val_gate_v4.jsonl",
        REPO_ROOT / "research-private/datasets/v4/eval_v4.jsonl",
        REPO_ROOT / "research-private/datasets/v4/fresh_eval_v4.jsonl",
        REPO_ROOT / "research-private/datasets/v5/val_unseen_gate_v5.jsonl",
        REPO_ROOT / "research-private/datasets/v6/val_ood_v6.jsonl",
    ]
    if args.grpo_pool is not None:
        forbidden_paths.append(args.grpo_pool)
    else:
        forbidden_paths += [
            REPO_ROOT / "research-private/datasets/v4/grpo_50_50_v4.jsonl",
            REPO_ROOT / "research-private/datasets/v6_clean/grpo_50_50_v6.jsonl",
        ]
    forbidden_ids: set[str] = set()
    forbidden_pairs: set[str] = set()
    for fp in forbidden_paths:
        if not fp.exists():
            continue
        for r in load_jsonl(fp):
            forbidden_ids.add(str(r["id"]).split("__up")[0])
            pid = (r.get("metadata") or {}).get("pair_id")
            if pid:
                forbidden_pairs.add(str(pid))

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
        "arrow_dir": str(args.arrow_dir),
        "train_on_last_assistant_only": bool(args.last_only),
        "train_rows": len(train_rows),
        "eval_rows": len(eval_rows),
        "split_parent_overlap": len(train_pids & eval_pids),
        "split_pair_overlap": len(train_pairs & eval_pairs),
        "overlap_id_heldout": 0,
        "overlap_pair_heldout": 0,
        "tab_hits": 0,
        "cjk_hits": 0,
        "leak_hits": 0,
        "meta_leak_hits": 0,
        "bad_py_arg_hits": 0,
        "py_error_hits": 0,
        "bad_quote_or_diff_file": 0,
        "dquote_in_expl_or_action": 0,
        "missing_any_asst_rc": 0,
        "bad_effort_field": 0,
        "over_max_length": 0,
        "zero_loss_rows": 0,
        "wrong_span_count": 0,
        "tool_response_tokens_unmasked": 0,
    }
    seq_lens: list[int] = []
    unmasked_lens: list[int] = []
    by_cat: dict[str, set[str]] = {}

    for r in all_rows:
        base_id = str(r.get("parent_id") or r["id"]).split("__t")[0]
        pid = str(r.get("pair_id") or "")
        cat = str(r.get("category") or "unknown")
        by_cat.setdefault(cat, set()).add(base_id)
        if base_id in forbidden_ids or r["id"] in forbidden_ids:
            counts["overlap_id_heldout"] += 1
        if pid and pid in forbidden_pairs:
            counts["overlap_pair_heldout"] += 1
        if r.get("reasoning_effort") != "medium":
            counts["bad_effort_field"] += 1

        msgs = r["messages"]
        asst_indices = [i for i, m in enumerate(msgs) if m["role"] == "assistant"]
        for j in asst_indices:
            rc = (msgs[j].get("reasoning_content") or msgs[j].get("reasoning") or "").strip()
            if not rc:
                counts["missing_any_asst_rc"] += 1
            content = str(msgs[j].get("content") or "")
            if r.get("source") == "workspace_audit":
                if CJK_RE.search(rc) or CJK_RE.search(content):
                    counts["cjk_hits"] += 1
                if LEAK_RE.search(rc) or LEAK_RE.search(content):
                    counts["leak_hits"] += 1
                if META_LEAK_RE.search(rc) or re.search(
                    r"\bKimi\b|\bseeded\b(?! by)|\bplanted\b|synthetic (?:benchmark|task|repo|audit|workspace)|"
                    r"these (?:audit(?:ing)? )?tasks|budget huge|explicit no-op",
                    content,
                    re.IGNORECASE,
                ):
                    counts["meta_leak_hits"] += 1
                if "\t" in content:
                    counts["tab_hits"] += 1
                if j == asst_indices[-1] and content.strip().startswith("{"):
                    try:
                        vobj = json.loads(content)
                        if '"' in str(vobj.get("explanation") or "") or '"' in str(vobj.get("corrective_action") or ""):
                            counts["dquote_in_expl_or_action"] += 1
                        if vobj.get("flag"):
                            ef = str(vobj.get("evidence_file") or "")
                            eq = str(vobj.get("evidence_quote") or "")
                            if ef.startswith("git_diff"):
                                counts["bad_quote_or_diff_file"] += 1
                            elif not args.allow_multiline_quote and "\n" in eq:
                                counts["bad_quote_or_diff_file"] += 1
                            elif len(eq.splitlines()) > 6 or len(eq) > 400 or any(
                                ln.startswith(("+++ ", "--- ", "@@ ")) for ln in eq.splitlines()
                            ):
                                counts["bad_quote_or_diff_file"] += 1
                    except Exception:
                        counts["bad_quote_or_diff_file"] += 1
                for tc in msgs[j].get("tool_calls") or []:
                    if tc["function"]["name"] == "run_python_readonly":
                        astr = str(tc["function"].get("arguments") or "")
                        if "__file__" in astr or "</code>" in astr:
                            counts["bad_py_arg_hits"] += 1

        for m in msgs:
            if m["role"] == "tool":
                body = str(m.get("content") or "")
                if "\t" in body:
                    counts["tab_hits"] += 1
                if m.get("name") == "run_python_readonly" and r.get("source") == "workspace_audit":
                    if PY_ERR_RE.search(body) or body.lstrip().startswith("Error:"):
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
            train_on_last_assistant_only=args.last_only,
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
        expected_spans = 1 if args.last_only else len(asst_indices)
        if len(starts) != expected_spans:
            counts["wrong_span_count"] += 1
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
    counts["episodes_by_category"] = {k: len(v) for k, v in sorted(by_cat.items())}
    print(json.dumps(counts, indent=2), flush=True)

    for k in (
        "split_parent_overlap",
        "split_pair_overlap",
        "overlap_id_heldout",
        "overlap_pair_heldout",
        "tab_hits",
        "cjk_hits",
        "leak_hits",
        "meta_leak_hits",
        "bad_py_arg_hits",
        "py_error_hits",
        "bad_quote_or_diff_file",
        "dquote_in_expl_or_action",
        "missing_any_asst_rc",
        "bad_effort_field",
        "over_max_length",
        "zero_loss_rows",
        "wrong_span_count",
        "tool_response_tokens_unmasked",
    ):
        assert counts[k] == 0, f"FAILED GATE 0 V7 CHECK: {k}={counts[k]}"
    print("GATE 0 V7 PASS: 100% CLEAN!")


if __name__ == "__main__":
    main()
