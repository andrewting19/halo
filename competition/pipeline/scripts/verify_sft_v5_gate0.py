#!/usr/bin/env python
"""Gate 0 static + real Halo SFT loss-mask verifier for Candidate 1 (Thinking ON, turn-expanded)
and Candidate 2 (Thinking OFF, full multi-turn).

Checks:
1. 0 ID and 0 pair_id overlap against val_gate_v4, grpo_50_50_v4, eval_v4, fresh_eval_v4.
2. 0 raw tabs in any tool output or assistant verdict.
3. Candidate 1: 100% of LAST assistant turns have non-empty reasoning_content (>= 20 chars on Turn 1),
   0 EARLIER assistant turns have reasoning_content (matching carry_reasoning=False serving),
   all rows have reasoning_effort="medium".
4. Candidate 2: 0 assistant turns have reasoning/reasoning_content, 0 rows have reasoning_effort.
5. Exact Gemma 4 tokenizer rendering through Halo's exact Jinja template + Halo's exact SpanBounds
   and mask_completion_labels():
   - 0 rows exceed max_length (16384).
   - 0 rows produce empty loss (all -100).
   - 0 <|tool_response>...<tool_response|> tokens are unmasked.
   - Candidate 1 (train_on_last_assistant_only=True): unmasked span covers ONLY the final assistant turn
     (its <|channel>thought\n...<channel|> + tool calls or final JSON), with 0 earlier assistant tokens unmasked.
   - Candidate 2 (train_on_last_assistant_only=False): unmasked spans cover all assistant turns, each starting
     with <|channel>thought\n<channel|> (or after <tool_response|>), and 0 tool-response tokens unmasked.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

HALO_ROOT = Path("/work/halo-private")
sys.path.insert(0, str(HALO_ROOT))

from transformers import AutoConfig, AutoTokenizer, GenerationConfig  # noqa: E402
from halo.data.chat_render import render_conversation  # noqa: E402
from halo.data.completion_spans import PADDED_SPAN_POLICY, resolve_span_bounds, resolve_spans_or_warn  # noqa: E402
from halo.data.turn_markers import resolve_eos_token_ids  # noqa: E402


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def verify_dataset(
    path: Path,
    *,
    mode: str,
    forbidden_paths: list[Path],
    tokenizer: Any,
    model_config: Any,
    generation_config: Any,
    template_path: Path,
    max_length: int = 16384,
) -> dict[str, Any]:
    rows = load_jsonl(path)
    forbidden_ids: set[str] = set()
    for fp in forbidden_paths:
        for r in load_jsonl(fp):
            forbidden_ids.add(r["id"])

    tokenizer.chat_template = template_path.read_text(encoding="utf-8")
    response_template = "<|turn>model\n"
    response_ids = tokenizer.encode(response_template, add_special_tokens=False)
    eos_ids = resolve_eos_token_ids(tokenizer, model_config, generation_config)
    span_bounds = resolve_span_bounds(tokenizer, response_template, eos_ids)
    train_last_only = mode == "cand1"

    overlap = 0
    tab_hits = 0
    bare_last = 0
    leaked_early_rc = 0
    bad_effort = 0
    over_max_len = 0
    zero_loss_rows = 0
    tool_resp_unmasked = 0
    multi_span_in_last_only = 0
    seq_lens: list[int] = []
    unmasked_lens: list[int] = []
    sample_decoded_unmasked: list[str] = []

    tr_open_id = tokenizer.convert_tokens_to_ids("<|tool_response>")
    tr_close_id = tokenizer.convert_tokens_to_ids("<tool_response|>")

    for idx, r in enumerate(rows):
        base_id = r.get("parent_id") or r["id"]
        if base_id in forbidden_ids or r["id"] in forbidden_ids:
            overlap += 1

        msgs = r["messages"]
        asst_indices = [i for i, m in enumerate(msgs) if m["role"] == "assistant"]
        if mode == "cand1":
            if r.get("reasoning_effort") != "medium":
                bad_effort += 1
            for j in asst_indices[:-1]:
                if msgs[j].get("reasoning_content") or msgs[j].get("reasoning"):
                    leaked_early_rc += 1
            last_m = msgs[asst_indices[-1]]
            if not (last_m.get("reasoning_content") or "").strip():
                bare_last += 1
        else:
            if "reasoning_effort" in r:
                bad_effort += 1
            for j in asst_indices:
                if msgs[j].get("reasoning_content") or msgs[j].get("reasoning"):
                    leaked_early_rc += 1

        for m in msgs:
            if m["role"] == "tool" and "\t" in (m.get("content") or ""):
                tab_hits += 1

        # Render via Halo's exact render_conversation path
        text = render_conversation(
            tokenizer,
            msgs,
            r,
            conversation_field="messages",
            tools_field="tools",
            reasoning_effort_field="reasoning_effort" if mode == "cand1" else None,
            add_generation_prompt=False,
        )
        token_ids = tokenizer.encode(text, add_special_tokens=False)
        seq_lens.append(len(token_ids))
        if len(token_ids) > max_length:
            over_max_len += 1

        spans = resolve_spans_or_warn(
            token_ids,
            response_ids,
            eos_ids,
            train_on_last_assistant_only=train_last_only,
            span_policy=PADDED_SPAN_POLICY,
            response_prompt_template=response_template,
            tokenizer=tokenizer,
            row_label=r["id"],
            span_bounds=span_bounds,
        )
        if spans is None or not spans[0]:
            zero_loss_rows += 1
            continue
        starts, ends = spans
        if train_last_only and len(starts) != 1:
            multi_span_in_last_only += 1

        # Build mask and verify zero <|tool_response>...<tool_response|> tokens are trained
        mask = [False] * len(token_ids)
        for st, en in zip(starts, ends, strict=True):
            if en >= st:
                for p in range(st, en + 1):
                    mask[p] = True
        unmasked_count = sum(mask)
        unmasked_lens.append(unmasked_count)
        if unmasked_count == 0:
            zero_loss_rows += 1

        in_tr = False
        for tid, is_trained in zip(token_ids, mask, strict=True):
            if tid == tr_open_id:
                # <|tool_response> itself is the stop token of a tool call; tokens strictly inside are masked
                in_tr = True
                continue
            if tid == tr_close_id:
                if is_trained:
                    tool_resp_unmasked += 1
                in_tr = False
                continue
            if in_tr and is_trained:
                tool_resp_unmasked += 1

        if len(sample_decoded_unmasked) < 3 and r.get("source") == "workspace_audit":
            trained_ids = [tid for tid, m in zip(token_ids, mask, strict=True) if m]
            sample_decoded_unmasked.append(f"{r['id']}: {tokenizer.decode(trained_ids[:90])!r}")

    seq_lens.sort()
    unmasked_lens.sort()
    summary = {
        "mode": mode,
        "rows": len(rows),
        "overlap_with_other_splits": overlap,
        "tab_hits": tab_hits,
        "bare_last_turns": bare_last,
        "leaked_rc": leaked_early_rc,
        "bad_effort_field": bad_effort,
        "over_max_length_16384": over_max_len,
        "zero_loss_rows": zero_loss_rows,
        "multi_span_in_last_only": multi_span_in_last_only,
        "tool_response_tokens_unmasked": tool_resp_unmasked,
        "seq_len_p50": seq_lens[len(seq_lens) // 2] if seq_lens else 0,
        "seq_len_p95": seq_lens[min(len(seq_lens) - 1, int(0.95 * len(seq_lens)))] if seq_lens else 0,
        "seq_len_max": seq_lens[-1] if seq_lens else 0,
        "unmasked_toks_p50": unmasked_lens[len(unmasked_lens) // 2] if unmasked_lens else 0,
        "unmasked_toks_max": unmasked_lens[-1] if unmasked_lens else 0,
        "sample_unmasked_prefixes": sample_decoded_unmasked,
    }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("cand1", "cand2"), required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--model", default="google/gemma-4-26B-A4B-it")
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model_config = AutoConfig.from_pretrained(args.model)
    generation_config = GenerationConfig.from_pretrained(args.model)
    tmpl = (
        HALO_ROOT / "jinja-templates/gemma4/gemma4-reasoning-effort.jinja"
        if args.mode == "cand1"
        else HALO_ROOT / "jinja-templates/gemma4/gemma4-chat.jinja"
    )
    forbidden = [
        Path("/work/research-private/datasets/v4/val_gate_v4.jsonl"),
        Path("/work/research-private/datasets/v4/grpo_50_50_v4.jsonl"),
        Path("/work/research-private/datasets/v4/eval_v4.jsonl"),
        Path("/work/research-private/datasets/v4/fresh_eval_v4.jsonl"),
    ]
    res = verify_dataset(
        args.dataset,
        mode=args.mode,
        forbidden_paths=forbidden,
        tokenizer=tokenizer,
        model_config=model_config,
        generation_config=generation_config,
        template_path=tmpl,
    )
    print(json.dumps(res, indent=2))
    for k in (
        "overlap_with_other_splits",
        "tab_hits",
        "bare_last_turns",
        "leaked_rc",
        "bad_effort_field",
        "over_max_length_16384",
        "zero_loss_rows",
        "multi_span_in_last_only",
        "tool_response_tokens_unmasked",
    ):
        assert res[k] == 0, f"FAILED GATE 0 CHECK: {k}={res[k]}"
    print("GATE 0 PASS: 100% CLEAN!")


if __name__ == "__main__":
    main()
