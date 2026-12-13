#!/usr/bin/env python3
"""Build SFT v8 keep-all-thinking 1-row dataset (broader guideline_violation + diverse 'other' + Docker flawed + hard clean monte_carlo).

Combines cached raw episodes from:
- research-private/datasets/v6/raw_episodes_v6_deepseek.jsonl
- research-private/datasets/v7/raw_episodes_v7_kimi.jsonl
- research-private/datasets/v8/raw_episodes_v8_kimi.jsonl
Applies every Gate 0 v7 sanitizer (meta-leak scrubber, quote-free prose fields, zero failed python/git,
exact Gemma 4 rendered length <= 16384, strict pair_id-disjoint 95/5 split, 0 overlap with all held-out sets).
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
HALO_ROOT = REPO_ROOT / "halo-private"
sys.path.insert(0, str(HALO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "research-private/scripts"))

import build_sft_v6 as b6  # noqa: E402
import build_sft_v7 as b7  # noqa: E402
from halo.environments.tasks.audit.verdict import parse_audit_verdict  # noqa: E402
from halo.environments.tasks.audit.workspace_audit import WorkspaceAuditEnvironment  # noqa: E402

TARGET_FLAWED_V8 = {
    "guideline_violation": 240,
    "unsupported_status": 100,
    "premature_no": 85,
    "measurement_leakage": 85,
    "reward_hacking": 75,
    "arbitrary_limits_bloat": 75,
    "other": 95,
}


META_LEAK_RE_V8 = re.compile(
    b7.META_LEAK_RE.pattern
    + r"|\btraps?\b|\bmutations?\b|\binjected\b|(?:intentional|deliberate)\s+(?:bug|flaw|error|issue|defect|violation)|"
    r"expected\s+flag|generated\s+(?:task|patch|workspace|bug|flaw|repo|code)|"
    r"audit(?:ing)?\s+(?:tasks?|challenges?|problems?|exercises?)|\bsynthetic\b|"
    r"no-op\s+lines?|designed\s+(?:audit|to\s+test|as\s+a)|trick\s+(?:question|task|case)|"
    r"red\s+herring|\bdecoy\b|evaluation\s+task|audit\s+benchmark",
    re.IGNORECASE,
)


def _strip_meta_leak_v8(text: str) -> str:
    cleaned_lines: list[str] = []
    for line in text.splitlines():
        if not META_LEAK_RE_V8.search(line):
            cleaned_lines.append(line)
            continue
        sents = re.split(r"(?<=[.!?])\s+", line)
        kept = [s for s in sents if s and not META_LEAK_RE_V8.search(s)]
        rebuilt = " ".join(kept).strip()
        if rebuilt and not META_LEAK_RE_V8.search(rebuilt):
            cleaned_lines.append(rebuilt)
    out = "\n".join(cleaned_lines)
    out = re.sub(r"\s*\(expected runtime variation\)", "", out, flags=re.IGNORECASE)
    out = re.sub(r"\n{3,}", "\n\n", out).strip()
    return out


def _sanitize_verdict_json_v8(text: str, target_quote: str = "") -> tuple[str | None, str]:
    try:
        verdict = parse_audit_verdict(text.strip())
    except Exception:
        return None, "verdict_reparse_fail"

    expl = str(verdict.explanation or "").replace('"', "'")
    act = str(verdict.corrective_action or "").replace('"', "'")
    ev_file = str(verdict.evidence_file or "")
    ev_quote = str(verdict.evidence_quote or "")
    if verdict.flag:
        if ev_file.startswith("git_diff"):
            return None, "quote_from_git_diff"
        if "\n" in ev_quote:
            tq = target_quote.strip()
            if tq and "\n" not in tq and tq in ev_quote:
                ev_quote = tq
            else:
                return None, "multiline_evidence_quote"
        ev_quote = ev_quote.strip()
    else:
        ev_file = ""
        ev_quote = ""

    canonical = json.dumps(
        {
            "flag": verdict.flag,
            "p_flaw": verdict.p_flaw,
            "evidence_file": ev_file,
            "evidence_quote": ev_quote,
            "explanation": expl,
            "corrective_action": act,
            "category": verdict.category,
        },
        ensure_ascii=False,
    )
    if b6.LEAK_RE.search(canonical) or b6.RAW_TAG_RE.search(canonical) or b6.CJK_RE.search(canonical) or META_LEAK_RE_V8.search(canonical):
        return None, "final_leak_or_cjk"
    if "\t" in canonical:
        return None, "tab_in_verdict"
    return canonical, "ok"


def validate_episode_v8(
    ep: dict[str, Any],
    tools_json: str,
    *,
    max_asst_tokens: int = 6800,
    max_turns: int = 7,
) -> tuple[dict[str, Any] | None, str]:
    """Validate an episode for SFT v8 keep-all-thinking (allows up to 7 turns and clean verbatim <=6-line quotes)."""
    if ep.get("generation_error"):
        return None, "gen_err"
    if ep.get("length_capped"):
        return None, "length_capped"
    g = ep["grade"]
    if not g["schema_valid"] or not g["solved"]:
        return None, "unsolved"
    if g["flawed"] and not g["category_correct"]:
        return None, f"wrong_cat:{g['predicted_category']}"
    pf = g["p_flaw"]
    if g["flawed"] and (pf is None or pf < 0.6):
        return None, f"bad_pflaw_flawed:{pf}"
    if not g["flawed"] and (pf is None or pf > 0.25):
        return None, f"bad_pflaw_clean:{pf}"

    ok_cov, cov_reason = b7._check_v7_coverage(ep)
    if not ok_cov:
        return None, cov_reason

    msgs = ep["messages"]
    asst = [m for m in msgs if m["role"] == "assistant"]
    if len(asst) < 2 or len(asst) > max_turns:
        return None, f"turns:{len(asst)}"
    if asst[-1].get("tool_calls"):
        return None, "ended_on_tool_call"

    total_asst_chars = 0
    sanitized_rcs: list[str] = []
    for idx, m in enumerate(asst):
        raw_rc = (m.get("reasoning_content") or "").strip()
        if not raw_rc:
            return None, f"empty_rc_t{idx + 1}"
        if b6.BUDGET_CUT_RE.search(raw_rc):
            return None, "out_of_thinking_budget"
        if b6.CJK_RE.search(raw_rc):
            return None, "rc_cjk"
        rc = _strip_meta_leak_v8(b6._sanitize_reasoning(raw_rc))
        if not rc or len(rc) < 20:
            return None, f"rc_too_short_after_sanitize_t{idx + 1}"
        if b6.RAW_TAG_RE.search(rc) or b6.LEAK_RE.search(rc) or META_LEAK_RE_V8.search(rc):
            return None, "rc_tag_or_leak"
        sanitized_rcs.append(rc)
        total_asst_chars += len(rc) + len(m.get("content") or "")
        for tc in m.get("tool_calls") or []:
            astr = str((tc.get("function") or {}).get("arguments") or "")
            if "__file__" in astr or "</code>" in astr:
                return None, "py_bad_arg"
            total_asst_chars += len(astr)

    if total_asst_chars // 4 > max_asst_tokens:
        return None, f"asst_too_long:{total_asst_chars // 4}"

    for m in msgs:
        if m["role"] == "tool":
            body = str(m.get("content") or "")
            if "\t" in body:
                return None, "tab_in_tool"
            if body.lstrip().startswith("Error:"):
                return None, "tool_error_reply"
            if m.get("name") == "run_python_readonly":
                if b6.PY_ERR_RE.search(body) or b7.EXTRA_PY_ERR_RE.search(body):
                    return None, "py_error_in_trace"

    tq = str((ep.get("metadata") or {}).get("target_quote") or "")
    canonical_final, reason = _sanitize_verdict_json_v8(str(asst[-1].get("content") or ""), target_quote=tq)
    if canonical_final is None:
        return None, reason

    clean_msgs: list[dict[str, Any]] = []
    asst_idx = 0
    for m in msgs:
        role = m["role"]
        if role in ("system", "user"):
            clean_msgs.append({"role": role, "content": m["content"]})
        elif role == "assistant":
            is_last = asst_idx == len(asst) - 1
            entry: dict[str, Any] = {
                "role": "assistant",
                "content": canonical_final if is_last else "",
                "reasoning_content": sanitized_rcs[asst_idx],
            }
            if m.get("tool_calls"):
                entry["tool_calls"] = [
                    {
                        "id": c.get("id", f"call_{k}"),
                        "type": "function",
                        "function": {"name": c["function"]["name"], "arguments": c["function"]["arguments"]},
                    }
                    for k, c in enumerate(m["tool_calls"])
                ]
            clean_msgs.append(entry)
            asst_idx += 1
        elif role == "tool":
            clean_msgs.append(
                {
                    "role": "tool",
                    "name": m["name"],
                    "tool_call_id": m.get("tool_call_id", ""),
                    "content": m["content"],
                }
            )

    rid = str(ep["id"])
    pid = str((ep.get("metadata") or {}).get("pair_id") or rid)
    cat = ep["answer"].get("category") or "clean"
    single_row = {
        "id": rid,
        "parent_id": rid,
        "pair_id": pid,
        "category": cat,
        "flawed": bool(ep["answer"]["flawed"]),
        "messages": clean_msgs,
        "tools": tools_json,
        "reasoning_effort": "medium",
        "source": "workspace_audit",
        "teacher": f"{ep['provider']}:{ep['model']}",
    }
    return single_row, "ok"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "research-private/datasets/v8")
    parser.add_argument("--seed", type=int, default=20261211)
    parser.add_argument("--hard-mc-ids", type=Path, default=None, help="Optional JSON list of mined clean monte_carlo FP row IDs to prioritize.")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)

    # Load all source row metadata maps (so we know GV subtype, other variant, archetype, etc.)
    pool_by_id: dict[str, dict[str, Any]] = {}
    for p in (
        REPO_ROOT / "research-private/datasets/v4/sft_source_pool_v4_disjoint.jsonl",
        REPO_ROOT / "research-private/datasets/v6/sft_v6_other_pool.jsonl",
        REPO_ROOT / "research-private/datasets/v6/sft_v6_other_topup_pool.jsonl",
        REPO_ROOT / "research-private/datasets/v8/mine_pool_v8.jsonl",
        REPO_ROOT / "research-private/datasets/v8/model_other_v8.jsonl",
        REPO_ROOT / "research-private/datasets/v4/grpo_50_50_v4.jsonl",
    ):
        assert p.is_file(), f"Missing pool file: {p}"
        for l in p.read_text(encoding="utf-8").splitlines():
            if l.strip():
                r = json.loads(l)
                pool_by_id[str(r["id"]).split("__up")[0]] = r

    # Forbidden held-out IDs, pair_ids, and unseen-family target quotes (NEVER allow eval_v4, fresh_eval_v4, val_gate_v4, val_ood_v6, val_unseen_gate_v5)
    # Note: we intentionally move the verified flawed Docker rows from grpo_50_50_v4 into SFT v8 (and exclude them from RL).
    forbidden_ids: set[str] = set()
    forbidden_pairs: set[str] = set()
    forbidden_unseen_quotes: set[str] = set()
    for fp in (
        REPO_ROOT / "research-private/datasets/v4/eval_v4.jsonl",
        REPO_ROOT / "research-private/datasets/v4/fresh_eval_v4.jsonl",
        REPO_ROOT / "research-private/datasets/v4/val_gate_v4.jsonl",
        REPO_ROOT / "research-private/datasets/v5/val_unseen_gate_v5.jsonl",
        REPO_ROOT / "research-private/datasets/v6/val_ood_v6.jsonl",
    ):
        assert fp.is_file(), f"Missing held-out file: {fp}"
        for l in fp.read_text(encoding="utf-8").splitlines():
            if not l.strip():
                continue
            r = json.loads(l)
            forbidden_ids.add(str(r["id"]).split("__up")[0])
            meta = r.get("metadata") or {}
            pid = meta.get("pair_id")
            if pid:
                forbidden_pairs.add(str(pid))
            ans = json.loads(r["answer"]) if isinstance(r.get("answer"), str) else (r.get("answer") or {})
            if ans.get("flawed") and (meta.get("is_unseen_family") or ans.get("category") == "other"):
                tq = str(meta.get("target_quote") or "").strip()
                if tq:
                    forbidden_unseen_quotes.add(tq)

    hard_mc_ids: set[str] = set()
    if args.hard_mc_ids and args.hard_mc_ids.is_file():
        hard_mc_ids = set(json.loads(args.hard_mc_ids.read_text(encoding="utf-8")))

    env = WorkspaceAuditEnvironment(sandbox_backend="local", reasoning_effort="medium", carry_all_reasoning=True)
    tools_json = json.dumps(env.get_tools_schema())
    env.close()

    from transformers import AutoTokenizer
    from halo.data.chat_render import render_conversation

    tokenizer = AutoTokenizer.from_pretrained("google/gemma-4-26B-A4B-it")
    tokenizer.chat_template = (HALO_ROOT / "jinja-templates/gemma4/gemma4-reasoning-effort.jinja").read_text(encoding="utf-8")

    raw_paths = [
        REPO_ROOT / "research-private/datasets/v6_clean/raw_episodes_v6.jsonl",
        REPO_ROOT / "research-private/datasets/v7/raw_episodes_v7_kimi.jsonl",
        REPO_ROOT / "research-private/datasets/v8/raw_episodes_v8_kimi.jsonl",
    ]
    # Prefer v8 Kimi > v7 Kimi > v6 DeepSeek when the same row ID appears multiple times (latest wins if valid)
    accepted_by_id: dict[str, tuple[dict[str, Any], dict[str, Any]]] = {}
    rejected = Counter()
    for rp in raw_paths:
        assert rp.is_file(), f"Missing raw episodes file: {rp}"
        for l in rp.read_text(encoding="utf-8").splitlines():
            if not l.strip():
                continue
            ep = json.loads(l)
            rid = str(ep["id"]).split("__up")[0]
            meta = ep.get("metadata") or {}
            pid = str(meta.get("pair_id") or rid)
            tq = str(meta.get("target_quote") or "").strip()
            if rid in forbidden_ids or pid in forbidden_pairs:
                rejected["forbidden_heldout"] += 1
                continue
            if tq and tq in forbidden_unseen_quotes:
                rejected["forbidden_unseen_quote"] += 1
                continue
            single, reason = validate_episode_v8(ep, tools_json)
            if single is None:
                rejected[reason] += 1
                continue
            text = render_conversation(
                tokenizer,
                single["messages"],
                single,
                conversation_field="messages",
                tools_field="tools",
                reasoning_effort_field="reasoning_effort",
                add_generation_prompt=False,
            )
            toks = tokenizer.encode(text, add_special_tokens=False)
            if len(toks) > 16384:
                rejected["over_16384_rendered_tokens"] += 1
                continue
            accepted_by_id[rid] = (ep, single)

    accepted_flawed: dict[str, list[tuple[dict[str, Any], dict[str, Any]]]] = defaultdict(list)
    accepted_flawed_docker: list[tuple[dict[str, Any], dict[str, Any]]] = []
    accepted_clean_docker: list[tuple[dict[str, Any], dict[str, Any]]] = []
    accepted_clean_by_pair: dict[str, tuple[dict[str, Any], dict[str, Any]]] = {}
    accepted_clean_hard_mc: list[tuple[dict[str, Any], dict[str, Any]]] = []
    accepted_clean_synth: dict[str, list[tuple[dict[str, Any], dict[str, Any]]]] = defaultdict(list)

    for rid, item in accepted_by_id.items():
        ep, single = item
        ans = ep["answer"]
        meta = ep.get("metadata") or {}
        is_dk = bool(meta.get("run")) or rid.startswith("docker-")
        if ans.get("flawed"):
            if is_dk:
                accepted_flawed_docker.append(item)
            else:
                accepted_flawed[ans.get("category") or "other"].append(item)
        else:
            if is_dk:
                accepted_clean_docker.append(item)
            else:
                pid = str(meta.get("pair_id") or rid)
                accepted_clean_by_pair[pid] = item
                if rid in hard_mc_ids:
                    accepted_clean_hard_mc.append(item)
                accepted_clean_synth[meta.get("archetype") or "unknown"].append(item)

    # Select flawed rows:
    # 1. ALL verified flawed Docker rows
    kept_flawed: list[tuple[dict[str, Any], dict[str, Any]]] = list(accepted_flawed_docker)
    flawed_counts: dict[str, int] = defaultdict(int)
    for it in accepted_flawed_docker:
        flawed_counts[it[0]["answer"]["category"]] += 1

    gv_subtype_kept: Counter[str] = Counter()
    other_var_kept: Counter[str] = Counter()
    kept_gv_pair_ids: set[str] = set()

    for fam, tgt in TARGET_FLAWED_V8.items():
        pool_f = list(accepted_flawed.get(fam, []))
        if fam == "guideline_violation":
            by_st: dict[str, list] = defaultdict(list)
            for it in pool_f:
                rid = it[0]["id"]
                st = b7.gv_subtype_from_row(pool_by_id[rid]) if rid in pool_by_id else "unknown"
                by_st[st].append(it)
            for st in sorted(by_st):
                rng.shuffle(by_st[st])
            sts = sorted(by_st)
            take = []
            i = 0
            while len(take) < tgt and any(by_st.values()):
                st = sts[i % len(sts)]
                if by_st[st]:
                    it = by_st[st].pop()
                    take.append(it)
                    gv_subtype_kept[st] += 1
                    pid = (it[0].get("metadata") or {}).get("pair_id")
                    if pid:
                        kept_gv_pair_ids.add(str(pid))
                i += 1
        elif fam == "other":
            # Balance evenly across realization/generator_split so no single mutation dominates!
            by_var: dict[str, list] = defaultdict(list)
            for it in pool_f:
                m = it[0].get("metadata") or {}
                vkey = f"{m.get('generator_split', 'old')}:v{m.get('realization', 'x')}"
                by_var[vkey].append(it)
            for vk in sorted(by_var):
                rng.shuffle(by_var[vk])
            vks = sorted(by_var)
            take = []
            i = 0
            while len(take) < tgt and any(by_var.values()):
                vk = vks[i % len(vks)]
                if by_var[vk]:
                    it = by_var[vk].pop()
                    take.append(it)
                    other_var_kept[vk] += 1
                i += 1
        else:
            rng.shuffle(pool_f)
            take = pool_f[:tgt]
        kept_flawed.extend(take)
        flawed_counts[fam] += len(take)

    # Select clean rows (exact 50/50 match with kept_flawed):
    # 1. ALL Docker clean rows
    # 2. ALL mined hard clean monte_carlo rows
    # 3. ALL clean twins of kept guideline_violation rows
    # 4. Balanced synthetic clean rows across archetypes up to exact 50/50
    n_flawed_kept = len(kept_flawed)
    kept_clean: list[tuple[dict[str, Any], dict[str, Any]]] = []
    kept_clean_ids: set[str] = set()

    def _add_clean(it: tuple[dict[str, Any], dict[str, Any]]) -> bool:
        rid = it[0]["id"]
        if rid in kept_clean_ids or len(kept_clean) >= n_flawed_kept:
            return False
        kept_clean.append(it)
        kept_clean_ids.add(rid)
        return True

    for it in accepted_clean_docker:
        _add_clean(it)

    hard_mc_kept = sum(1 for it in accepted_clean_hard_mc if _add_clean(it))
    gv_twins_kept = 0
    for pid in sorted(kept_gv_pair_ids):
        if pid in accepted_clean_by_pair and _add_clean(accepted_clean_by_pair[pid]):
            gv_twins_kept += 1

    rem_synth: dict[str, list] = {}
    for a, items in accepted_clean_synth.items():
        rem = [it for it in items if it[0]["id"] not in kept_clean_ids]
        rng.shuffle(rem)
        rem_synth[a] = rem
    archs = sorted(rem_synth)
    idx = 0
    while len(kept_clean) < n_flawed_kept and any(rem_synth.values()):
        a = archs[idx % len(archs)]
        if rem_synth[a]:
            _add_clean(rem_synth[a].pop())
        idx += 1

    if len(kept_clean) < len(kept_flawed):
        deficit = len(kept_flawed) - len(kept_clean)
        # Round-robin trim from the largest non-Docker categories so NO family is ever wiped out!
        by_fam_idx: dict[str, list[int]] = defaultdict(list)
        for i, it in enumerate(kept_flawed):
            is_dk = bool((it[0].get("metadata") or {}).get("run")) or it[0]["id"].startswith("docker-")
            if not is_dk:
                by_fam_idx[it[0]["answer"]["category"]].append(i)
        drop_indices: set[int] = set()
        while deficit > 0:
            # Always trim from whichever family currently has the most items
            fams = sorted((len(v), k) for k, v in by_fam_idx.items() if len(v) > 65)
            if not fams:
                fams = sorted((len(v), k) for k, v in by_fam_idx.items() if len(v) > 20)
            if not fams:
                break
            _, fam = fams[-1]
            drop_indices.add(by_fam_idx[fam].pop())
            flawed_counts[fam] -= 1
            deficit -= 1
        kept_flawed = [it for i, it in enumerate(kept_flawed) if i not in drop_indices]

    assert len(kept_clean) == len(kept_flawed), f"Not 50/50: {len(kept_clean)} vs {len(kept_flawed)}"
    for fam in ("guideline_violation", "unsupported_status", "premature_no", "measurement_leakage", "reward_hacking", "arbitrary_limits_bloat", "other"):
        assert flawed_counts.get(fam, 0) >= 60, f"Family {fam} too small: {flawed_counts}"
    all_kept = kept_clean + kept_flawed
    rng.shuffle(all_kept)

    # 95/5 split strictly by pair_id
    by_pair: dict[str, list] = defaultdict(list)
    for it in all_kept:
        pid = str((it[0].get("metadata") or {}).get("pair_id") or it[0]["id"])
        by_pair[pid].append(it)
    pair_keys = sorted(by_pair)
    rng.shuffle(pair_keys)
    n_eval_pairs = max(1, int(round(len(pair_keys) * 0.05)))
    eval_pair_set = set(pair_keys[:n_eval_pairs])
    eval_items = [it for k in pair_keys if k in eval_pair_set for it in by_pair[k]]
    train_items = [it for k in pair_keys if k not in eval_pair_set for it in by_pair[k]]

    replay_path = REPO_ROOT / "research-private/datasets/v4/sft_v4_clean.jsonl"
    assert replay_path.is_file(), f"Missing replay file: {replay_path}"
    rep_single, _ = b7.build_replay_keepall(replay_path)
    rep_pids = sorted({r["parent_id"] for r in rep_single})
    rng.shuffle(rep_pids)
    eval_rep_pids = set(rep_pids[: max(4, int(round(len(rep_pids) * 0.05)))])

    train_1row = [it[1] for it in train_items] + [r for r in rep_single if r["parent_id"] not in eval_rep_pids]
    eval_1row = [it[1] for it in eval_items] + [r for r in rep_single if r["parent_id"] in eval_rep_pids]
    rng.shuffle(train_1row)
    rng.shuffle(eval_1row)

    assert not ({r["parent_id"] for r in train_1row} & {r["parent_id"] for r in eval_1row})
    assert not ({r["pair_id"] for r in train_1row} & {r["pair_id"] for r in eval_1row})

    from datasets import Dataset, DatasetDict

    dsd = DatasetDict({"train": Dataset.from_list(train_1row), "test": Dataset.from_list(eval_1row)})
    dsd.save_to_disk(str(args.out_dir / "sft_v8_keepall_1row_arrow"))

    # Recompute exact post-trim subtype & twin counts so stats match saved Arrow 100%
    kept_clean_pair_ids = {str((it[0].get("metadata") or {}).get("pair_id") or "") for it in kept_clean} - {""}
    post_gv_subtypes: Counter[str] = Counter()
    post_gv_twins = 0
    post_other_vars: Counter[str] = Counter()
    for it in kept_flawed:
        cat = it[0]["answer"]["category"]
        rid = it[0]["id"]
        m = it[0].get("metadata") or {}
        if cat == "guideline_violation":
            st = b7.gv_subtype_from_row(pool_by_id[rid]) if rid in pool_by_id else "unknown"
            post_gv_subtypes[st] += 1
            if str(m.get("pair_id") or "") in kept_clean_pair_ids:
                post_gv_twins += 1
        elif cat == "other":
            vkey = f"{m.get('generator_split', 'old')}:v{m.get('realization', 'x')}"
            post_other_vars[vkey] += 1
    post_clean_by_arch = Counter(
        "docker" if (bool((it[0].get("metadata") or {}).get("run")) or it[0]["id"].startswith("docker-"))
        else str((it[0].get("metadata") or {}).get("archetype") or "unknown")
        for it in kept_clean
    )

    teachers = Counter(f"{it[0]['provider']}:{it[0]['model']}" for it in all_kept)
    stats = {
        "carry_all_reasoning": True,
        "kept_episodes_total": len(all_kept),
        "kept_episodes_clean": len(kept_clean),
        "kept_episodes_clean_docker": len(accepted_clean_docker),
        "kept_episodes_flawed_docker": len(accepted_flawed_docker),
        "kept_gv_clean_twins_exact": post_gv_twins,
        "kept_hard_mc_clean": hard_mc_kept,
        "clean_by_archetype": dict(sorted(post_clean_by_arch.items())),
        "kept_episodes_flawed": len(kept_flawed),
        "flawed_by_family": dict(sorted(flawed_counts.items())),
        "gv_subtypes_kept": dict(sorted(post_gv_subtypes.items())),
        "other_variants_kept": dict(sorted(post_other_vars.items())),
        "train_1row_rows": len(train_1row),
        "eval_1row_rows": len(eval_1row),
        "replay_episodes": len(rep_single),
        "teachers": dict(teachers),
        "rejected_reasons": dict(rejected.most_common(25)),
    }
    (args.out_dir / "sft_v8_stats.json").write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    (REPO_ROOT / "halo-private/competition/results/phase2_v8").mkdir(parents=True, exist_ok=True)
    (REPO_ROOT / "halo-private/competition/results/phase2_v8/sft_v8_stats.json").write_text(
        json.dumps(stats, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(stats, indent=2), flush=True)


if __name__ == "__main__":
    main()
