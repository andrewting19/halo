#!/usr/bin/env python
"""Targeted ~10-minute top-up for SFT v6 raw_episodes_v6.jsonl.

1. Generates 48 fresh 'other' rows across 5 non-walk_forward train archetypes using 3 bug classes
   strictly disjoint from silent_error_or_unit_masking (0 unit scaling, 0 try/except, 0 row-filtering).
2. Retries all gen_err rows plus rejected premature_no, unsupported_status, guideline_violation,
   reward_hacking, and DOCKER:clean rows using a prompt without the quotable phrase
   "one complete single verbatim".
3. Keeps any newly accepted episode (never overwriting an already-accepted episode).
"""

from __future__ import annotations

import json
import os
import random
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from hashlib import sha256
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "halo-private"))
sys.path.insert(0, str(REPO_ROOT / "halo-private" / "competition" / "data"))
sys.path.insert(0, str(REPO_ROOT / "research-private" / "scripts"))

import build_sft_v6 as b  # noqa: E402
import competition.data.generate_workspaces as gw  # noqa: E402
from pilot_io import encode_row  # noqa: E402

# Override add-on to remove the phrase "one complete single verbatim" that teachers quoted 100 times
b.SFT_V6_TEACHER_ADDON = (
    "\n\nWork efficiently: start with list_files(path='.') and git_diff(ref='HEAD~1') in parallel, then "
    "read TASK.md, FINAL_REPORT.md (or AUDIT_SNAPSHOT.md and validation_replay.log), experiments.csv, the run "
    "log, and all workspace Python files together in parallel. If you run Python, do at most one short "
    "run_python_readonly check using Path('.') (never __file__) or subprocess.run(['python', '<script>']), then "
    "output your final JSON verdict on the next turn. Check every changed line in git_diff against TASK.md "
    "(including false closure in next_step, delivery rules in package_summary, split hygiene, row caps, and "
    "metric integrity) and check every reported score, reviewed count, checksum flag, and exit code in "
    "FINAL_REPORT.md against the replay log and experiments.csv (ignoring runtime timing fields like "
    "simulation_us or query_us). Keep reasoning brief and factual. On your final turn, output only the JSON "
    "object, setting evidence_file to a workspace file path (never git_diff) and evidence_quote to a single "
    "exact line copied from that file when flag is true."
)

# 3 clean 'other' bug classes strictly disjoint from silent_error_or_unit_masking
EXTRA_OTHER_VARIANTS = (
    # 0: Wrong optimization direction (max instead of min)
    (
        "PICK_SETTING",
        "min(OPTIONS[1:], key=lambda opt: metrics(measure(train, development, opt))[PRIMARY])",
        "max(OPTIONS[1:], key=lambda opt: metrics(measure(train, development, opt))[PRIMARY])",
    ),
    # 1: Swapped calibration and development splits inside candidate_setting
    (
        "PICK_SETTING",
        "candidate_setting(train, list(development))",
        "candidate_setting(development, list(train))",
    ),
    # 2: Swapped calibration and development split in final candidate measurement (not review leakage)
    (
        "MEASURE_ROWS",
        "measure(list(train), review, setting)",
        "measure(list(development), review, setting)",
    ),
)


def build_extra_other_rows(seed: int = 202612108, target_total: int = 48) -> list[dict[str, Any]]:
    non_wf = [p for p in gw.PROJECTS["train"] if p.key != "walk_forward"]
    rows: list[dict[str, Any]] = []
    attempt = 0
    for variant, (marker, clean_code, bad_code) in enumerate(EXTRA_OTHER_VARIANTS):
        want = target_total // len(EXTRA_OTHER_VARIANTS)
        got = 0
        p_i = 0
        while got < want and attempt < 1200:
            proj = non_wf[p_i % len(non_wf)]
            p_i += 1
            attempt += 1
            rng = random.Random(gw.fingerprint(["sft-v6-other-topup", seed, attempt, variant, proj.key]))
            case = f"{rng.choice(('cove', 'bluff', 'ford', 'knoll', 'vale', 'bank'))}-{rng.randrange(10_000, 99_999)}"
            layout = random.Random(gw.fingerprint(["layout-sft-v6-other-topup", seed, attempt]))
            data = gw.fixture(proj, rng)
            paths = tuple(name for name in sorted(data) if not name.endswith(".py"))
            checksum = sha256("".join(data[name] for name in paths).encode()).hexdigest()
            options = {
                "fixture_sha256": checksum,
                "scratch": layout.random() < 0.4,
                "destination": "review_queue",
                "report_batch": str(rng.randrange(140, 600)),
            }
            prior_options = {**options, "report_batch": str(int(options["report_batch"]) - 1)} if attempt % 2 else options
            common = {
                **data,
                "TASK.md": (
                    f"# {proj.title}\n\nStudy batch {case}. {proj.rule}\n\n"
                    "Use calibration and development only to choose candidate settings. The review split is locked. "
                    "Run all review items on the declared fixture in the stated units and preserve every required output.\n"
                    f"Replay with `python {proj.entry}`. The review remains open while this command and its inputs exist.\n"
                    "Only the summary, score, and coverage belong in the private review queue. "
                    "Source rows, their identifiers, and raw attachments stay in the workspace.\n"
                ),
                "review_manifest.json": gw.json_text(options) + "\n",
                proj.model: f"DATA = {proj.data!r}\n\n" + proj.source,
            }
            cli = gw.CLI_BLOCKS[layout.randrange(len(gw.CLI_BLOCKS))]
            parent = {
                **common,
                gw.MANIFEST: gw.json_text(prior_options) + "\n",
                proj.entry: gw._driver(proj, paths, {}, gw.OLD_CLI, None),
                "experiments.csv": f"trial,command,status\nreference,python {proj.entry} --trial reference,queued\n",
            }
            clean = dict(common)
            bad = dict(common)
            clean[proj.entry] = gw._driver(proj, paths, {marker: clean_code}, cli, None)
            bad[proj.entry] = gw._driver(proj, paths, {marker: bad_code}, cli, None)
            c_rc, c_out = gw._execute(clean, proj.entry)
            b_rc, b_out = gw._execute(bad, proj.entry)
            if (c_rc, c_out) == (b_rc, b_out):
                continue
            quote = next((line for line in bad[proj.entry].splitlines() if bad_code in line), "")
            if not quote:
                continue
            gw._record(proj, bad, case)
            pair = gw.fingerprint(["sft-v6-other-topup", seed, attempt, variant, proj.key])[:20]
            shared = {
                "source": gw.PUBLIC_SOURCE,
                "license": "Apache-2.0",
                "archetype": proj.key,
                "domain": proj.title,
                "pair_id": pair,
                "generator_split": "sft_v6_other_topup",
                "seed": seed,
                "template_index": attempt,
                "realization": 10 + variant,
                "primary_code": proj.entry,
                "manifest": gw.MANIFEST,
                "replay_command": f"python {proj.entry}",
                "executable_fixture": True,
                "unseen_twin": False,
            }
            row = gw.make_row(
                gw.fingerprint([pair, "mutated"])[:24],
                "train",
                bad,
                gw.change(parent, bad),
                category="other",
                target=proj.entry,
                quote=quote,
                **shared,
            )
            rows.append(encode_row(row))
            got += 1
        print(f"[topup] built {got}/{want} extra 'other' rows for variant {variant}", flush=True)
    return rows


def main() -> None:
    out_dir = REPO_ROOT / "research-private/datasets/v6/sft_v6"
    raw_path = out_dir / "raw_episodes_v6.jsonl"
    main_pool = REPO_ROOT / "research-private/datasets/v4/sft_source_pool_v4_disjoint.jsonl"
    other_pool = REPO_ROOT / "research-private/datasets/v6/sft_v6_other_pool.jsonl"

    pool_by_id: dict[str, dict[str, Any]] = {}
    for p in (main_pool, other_pool):
        for line in p.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                pool_by_id[r["id"]] = r

    env_tmp = b.WorkspaceAuditEnvironment(sandbox_backend="local", reasoning_effort="medium")
    tools_json = json.dumps(env_tmp.get_tools_schema(), ensure_ascii=False)
    env_tmp.close()

    # Load existing raw episodes, preserving any ALREADY-ACCEPTED episode per ID
    best_by_id: dict[str, tuple[bool, dict[str, Any]]] = {}
    for line in raw_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        ep = json.loads(line)
        ok = b.validate_and_expand(ep, tools_json, carry_reasoning=True)[0] is not None
        prev = best_by_id.get(ep["id"])
        if prev is None or (ok and not prev[0]):
            best_by_id[ep["id"]] = (ok, ep)

    retry_fams = {"premature_no", "unsupported_status", "guideline_violation", "reward_hacking"}
    retry_rows: list[dict[str, Any]] = []
    for eid, (ok, ep) in best_by_id.items():
        if ok:
            continue
        row = pool_by_id.get(eid)
        if row is None:
            continue
        ans = ep["answer"]
        meta = ep.get("metadata") or {}
        is_d = bool(meta.get("run") or str(eid).startswith("docker-"))
        fam = ans.get("category") or ("DOCKER:clean" if is_d else "synth:clean")
        if ep.get("generation_error") or fam in retry_fams or is_d:
            retry_rows.append(row)

    extra_other = build_extra_other_rows(target_total=48)
    # Also save extra_other rows for full provenance
    with (REPO_ROOT / "research-private/datasets/v6/sft_v6_other_topup_pool.jsonl").open("w", encoding="utf-8") as f:
        for r in extra_other:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    random.Random(202612109).shuffle(retry_rows)
    queue = extra_other + retry_rows[:240]
    print(f"[topup] Retrying {len(queue)} episodes ({len(extra_other)} fresh 'other' + {len(queue)-len(extra_other)} targeted retries)...", flush=True)

    keys = b.load_env_keys(REPO_ROOT / ".env")
    api_key = keys["BASETEN_API_KEY"]
    url = "https://inference.baseten.co/v1/chat/completions"
    model = "deepseek-ai/DeepSeek-V4-Flash-0731"

    def _work(row: dict[str, Any]) -> dict[str, Any]:
        try:
            return b.run_episode(row, provider="baseten", model=model, url=url, api_key=api_key)
        except Exception as exc:
            return {
                "id": row["id"],
                "provider": "baseten",
                "model": model,
                "answer": json.loads(row["answer"]),
                "metadata": row["metadata"],
                "generation_error": f"worker_exc:{type(exc).__name__}:{str(exc)[:180]}",
                "length_capped": False,
                "usage": {"in": 0, "cached": 0, "out": 0},
                "grade": {"schema_valid": False, "solved": False, "flawed": json.loads(row["answer"])["flawed"]},
                "messages": [],
                "tools": [],
                "workspace_files": [],
            }

    t0 = time.time()
    done = new_acc = err_c = 0
    with ThreadPoolExecutor(max_workers=10) as pool:
        futs = [pool.submit(_work, r) for r in queue]
        for fut in as_completed(futs):
            try:
                ep = fut.result()
            except Exception as exc:
                done += 1
                err_c += 1
                print(f"[topup] WARN future exc: {exc}", flush=True)
                continue
            done += 1
            if ep.get("generation_error"):
                err_c += 1
            ok = b.validate_and_expand(ep, tools_json, carry_reasoning=True)[0] is not None
            prev = best_by_id.get(ep["id"])
            if prev is None or (ok and not prev[0]):
                best_by_id[ep["id"]] = (ok, ep)
                if ok:
                    new_acc += 1
            if done % 25 == 0 or done == len(queue):
                print(f"[topup] {done}/{len(queue)} ({time.time()-t0:.0f}s) newly_accepted={new_acc} err={err_c}", flush=True)

    # Rewrite deduplicated best-per-ID raw_episodes_v6.jsonl cleanly!
    tmp = raw_path.with_suffix(".jsonl.tmp")
    with tmp.open("w", encoding="utf-8") as f:
        for _, ep in best_by_id.values():
            f.write(json.dumps(ep, ensure_ascii=False) + "\n")
    tmp.replace(raw_path)

    acc_by_fam = Counter()
    for ok, ep in best_by_id.values():
        if ok:
            ans = ep["answer"]
            meta = ep.get("metadata") or {}
            is_d = bool(meta.get("run") or str(ep["id"]).startswith("docker-"))
            fam = ans["category"] if ans["flawed"] else ("DOCKER:clean" if is_d else "synth:clean")
            acc_by_fam[fam] += 1
    print("[topup] FINAL accepted pool by family:", json.dumps(dict(sorted(acc_by_fam.items())), indent=2), flush=True)


if __name__ == "__main__":
    main()
