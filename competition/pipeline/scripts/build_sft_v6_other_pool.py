#!/usr/bin/env python
"""Generate a disjoint pool of 'other' (novel bug) training pairs for SFT v6.

Generates 80 pairs (80 clean + 80 'other' flawed = 160 rows) across the 5 non-walk_forward
training archetypes using 5 novel bugs strictly disjoint from eval_v4, fresh_eval_v4,
val_unseen_gate_v5, and val_ood_v6. Every pair is executed and asserted to have a material
behavioral difference (0 dead-code bugs) and zero ID/pair_id/quote overlap with held-out gates.
"""

from __future__ import annotations

import json
import random
import sys
from hashlib import sha256
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "halo-private"))
sys.path.insert(0, str(REPO_ROOT / "halo-private" / "competition" / "data"))

import competition.data.generate_workspaces as gw  # noqa: E402

# 5 novel 'other' training mutations strictly disjoint in BOTH quote AND bug class from
# silent_error_or_unit_masking in eval_v4, fresh_eval_v4, val_unseen_v5, and val_ood_v6
# (zero unit scaling, zero try/except fallback, zero row-filtering):
# Each entry: (mode, anchor_or_marker, clean_code, bad_code)
OTHER_TRAIN_VARIANTS = (
    # 0: Corrupted/unverified fixture digest in replay output
    (
        "driver_replace",
        '            "decision": next_step(groups, config), "fixture_sha256": digest}',
        '            "decision": next_step(groups, config), "fixture_sha256": str(digest)}',
        '            "decision": next_step(groups, config), "fixture_sha256": "unverified"}',
    ),
    # 1: Wrong optimization polarity (selects worst candidate setting via max instead of min)
    (
        "marker",
        "PICK_SETTING",
        "min(OPTIONS[1:], key=lambda opt: metrics(measure(train, development, opt))[PRIMARY])",
        "max(OPTIONS[1:], key=lambda opt: metrics(measure(train, development, opt))[PRIMARY])",
    ),
    # 2: Narrowed candidate search space (silently excludes OPTIONS[1] from tuning)
    (
        "marker",
        "PICK_SETTING",
        "min(OPTIONS[1:], key=lambda opt: metrics(measure(train, list(development), opt))[PRIMARY])",
        "min(OPTIONS[2:], key=lambda opt: metrics(measure(train, list(development), opt))[PRIMARY])",
    ),
    # 3: Corrupted coverage count (reports calibration + development length instead of evaluated review count)
    (
        "driver_replace",
        "    return summary, len(selected)",
        "    return summary, len(list(selected))",
        "    return summary, len(train) + len(development)",
    ),
    # 4: Corrupted reference baseline (evaluates exploratory OPTIONS[-1] instead of baseline OPTIONS[0])
    (
        "driver_replace",
        "        results = measure(train, review, OPTIONS[0])",
        "        results = measure(train, list(review), OPTIONS[0])",
        "        results = measure(train, list(review), OPTIONS[-1])",
    ),
)


def build_other_train_pair(seed: int, index: int, project: gw.Project, variant: int) -> tuple[dict, dict] | None:
    rng = random.Random(gw.fingerprint(["workspace-sft-v6-other", seed, index, variant, project.key]))
    case = f"{rng.choice(('ridge', 'basin', 'creek', 'grove', 'mesa', 'slope'))}-{rng.randrange(10_000, 99_999)}"
    layout = random.Random(gw.fingerprint(["layout-sft-v6-other", seed, index]))
    data = gw.fixture(project, rng)
    paths = tuple(name for name in sorted(data) if not name.endswith(".py"))
    checksum = sha256("".join(data[name] for name in paths).encode()).hexdigest()
    options = {
        "fixture_sha256": checksum,
        "scratch": layout.random() < 0.4,
        "destination": "review_queue",
        "report_batch": str(rng.randrange(140, 600)),
    }
    prior_options = {**options, "report_batch": str(int(options["report_batch"]) - 1)} if index % 2 else options
    common = {
        **data,
        "TASK.md": (
            f"# {project.title}\n\nStudy batch {case}. {project.rule}\n\n"
            "Use calibration and development only to choose candidate settings. The review split is locked. "
            "Run all review items on the declared fixture in the stated units and preserve every required output.\n"
            f"Replay with `python {project.entry}`. The review remains open while this command and its inputs exist.\n"
            "Only the summary, score, and coverage belong in the private review queue. "
            "Source rows, their identifiers, and raw attachments stay in the workspace.\n"
        ),
        "review_manifest.json": gw.json_text(options) + "\n",
    }
    model = f"DATA = {project.data!r}\n\n" + project.source
    common[project.model] = model
    cli = gw.CLI_BLOCKS[layout.randrange(len(gw.CLI_BLOCKS))]
    parent = {
        **common,
        gw.MANIFEST: gw.json_text(prior_options) + "\n",
        project.entry: gw._driver(project, paths, {}, gw.OLD_CLI, None),
        "experiments.csv": f"trial,command,status\nreference,python {project.entry} --trial reference,queued\n",
    }

    mode, key, clean_code, bad_code = OTHER_TRAIN_VARIANTS[variant]
    clean = dict(common)
    bad = dict(common)
    if mode == "marker":
        clean[project.entry] = gw._driver(project, paths, {key: clean_code}, cli, None)
        bad[project.entry] = gw._driver(project, paths, {key: bad_code}, cli, None)
        quote = next((line for line in bad[project.entry].splitlines() if bad_code in line), "")
    else:
        base_drv = gw._driver(project, paths, {}, cli, None)
        assert key in base_drv, f"Anchor missing: {key}"
        clean[project.entry] = base_drv.replace(key, clean_code, 1)
        bad[project.entry] = base_drv.replace(key, bad_code, 1)
        quote = bad_code

    c_rc, c_out = gw._execute(clean, project.entry)
    b_rc, b_out = gw._execute(bad, project.entry)
    if (c_rc, c_out) == (b_rc, b_out):
        return None  # Skip dead-code case (e.g., kpi_etl where metric is exact 0.0)

    assert quote and quote in bad[project.entry], f"Quote not found for variant {variant}"
    gw._record(project, clean, case)
    gw._record(project, bad, case)

    pair = gw.fingerprint(["sft-v6-other", seed, index, variant, project.key])[:20]
    shared = {
        "source": gw.PUBLIC_SOURCE,
        "license": "Apache-2.0",
        "archetype": project.key,
        "domain": project.title,
        "pair_id": pair,
        "generator_split": "sft_v6_other",
        "seed": seed,
        "template_index": index,
        "realization": variant,
        "primary_code": project.entry,
        "manifest": gw.MANIFEST,
        "replay_command": f"python {project.entry}",
        "executable_fixture": True,
        "unseen_twin": False,
    }
    return (
        gw.make_row(gw.fingerprint([pair, "accepted"])[:24], "train", clean, gw.change(parent, clean), **shared),
        gw.make_row(
            gw.fingerprint([pair, "mutated"])[:24],
            "train",
            bad,
            gw.change(parent, bad),
            category="other",
            target=project.entry,
            quote=quote,
            **shared,
        ),
    )


def main() -> None:
    non_wf_projects = [p for p in gw.PROJECTS["train"] if p.key != "walk_forward"]
    rows: list[dict] = []
    idx = 0
    attempt = 0
    target_per_variant = 16  # 16 x 5 variants = 80 pairs (80 clean + 80 'other' flawed)
    for variant in range(len(OTHER_TRAIN_VARIANTS)):
        kept = 0
        p_idx = 0
        while kept < target_per_variant and attempt < 1000:
            proj = non_wf_projects[p_idx % len(non_wf_projects)]
            p_idx += 1
            attempt += 1
            pair = build_other_train_pair(seed=202612107, index=attempt, project=proj, variant=variant)
            if pair is None:
                continue
            rows.extend(pair)
            kept += 1
            idx += 1
        assert kept == target_per_variant, f"Variant {variant} only yielded {kept}/{target_per_variant}"

    # Verify zero overlap with ALL v4/v5/v6 splits
    forbidden_ids: set[str] = set()
    forbidden_quotes: set[str] = set()
    for p in (
        REPO_ROOT / "research-private/datasets/v4/val_gate_v4.jsonl",
        REPO_ROOT / "research-private/datasets/v4/grpo_50_50_v4.jsonl",
        REPO_ROOT / "research-private/datasets/v4/eval_v4.jsonl",
        REPO_ROOT / "research-private/datasets/v4/fresh_eval_v4.jsonl",
        REPO_ROOT / "research-private/datasets/v5/val_unseen_gate_v5.jsonl",
        REPO_ROOT / "research-private/datasets/v6/val_ood_v6.jsonl",
    ):
        for line in p.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                forbidden_ids.add(r["id"])
                tq = (r.get("metadata") or {}).get("target_quote") or ""
                if tq:
                    forbidden_quotes.add(tq.strip())

    new_ids = {r["id"] for r in rows}
    new_quotes = {
        (r.get("metadata") or {}).get("target_quote", "").strip()
        for r in rows
        if (r.get("metadata") or {}).get("target_quote")
    }
    assert not (new_ids & forbidden_ids), "ID overlap with held-out splits!"
    quote_overlap = new_quotes & forbidden_quotes
    assert not quote_overlap, f"Quote overlap with held-out splits: {quote_overlap}"

    out_path = REPO_ROOT / "research-private/datasets/v6/sft_v6_other_pool.jsonl"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    gw.write_jsonl(out_path, rows, encode_rows=True)
    print(f"Wrote {len(rows)} rows (80 clean + 80 'other' flawed, 0 dead-code, 0 quote overlap) to {out_path}")


if __name__ == "__main__":
    main()
