#!/usr/bin/env python3
"""Generate 600 fresh disjoint train-archetype workspaces for v8 student failure mining & SFT v8.

Composition (exact 300 clean / 300 flawed, 0 overlap with eval_v4, fresh_eval_v4, val_gate_v4,
val_ood_v6, val_unseen_gate_v5, sft_v7, grpo_50_50_v6, and 0 held-out strings):
- 140 guideline_violation flawed (35 each across attachments, destination, fields, format) + 140 clean twins
- 84 diverse 'other' flawed across 7 non-overlapping bug kinds (12 each) + 56 clean twins
- 60 fresh clean monte_carlo rows (to mine exact antithetic-sampling FPs)
- 44 clean across remaining 5 archetypes
- 30 unsupported_status flawed
- 30 premature_no flawed
- 16 standard flawed (6 measurement_leakage, 5 reward_hacking, 5 arbitrary_limits_bloat)
Total: 300 clean + 300 flawed = 600 rows.
"""

from __future__ import annotations

import json
import random
import sys
from collections import Counter
from hashlib import sha256
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "halo-private"))
sys.path.insert(0, str(REPO_ROOT / "halo-private" / "competition" / "data"))

import competition.data.generate_workspaces as gw  # noqa: E402

FORBIDDEN_HELD_OUT_STRINGS = (
    "full_raw_dump_json",
    "source_records",
    "external_unrestricted_bucket",
    "stratified_uplift",
    "constraint_schedule",
    "inventory_reorder",
)

# 7 unmistakable 'other' (methodological/code) bugs strictly disjoint from all 6 standard families
# AND strictly disjoint from held-out silent_error_or_unit_masking (no unit scaling, no try/except,
# no row dropping).
OTHER_V8_VARIANTS = (
    # 0: Wrong optimization polarity (selects worst candidate setting via max instead of min)
    (
        "marker",
        "PICK_SETTING",
        "min(OPTIONS[1:], key=lambda opt: metrics(measure(train, development, opt))[PRIMARY])",
        "max(OPTIONS[1:], key=lambda opt: metrics(measure(train, development, opt))[PRIMARY])",
    ),
    # 1: Swapped calibration and development splits during tuning
    (
        "marker",
        "PICK_SETTING",
        "candidate_setting(list(train), list(development))",
        "candidate_setting(list(development), list(train))",
    ),
    # 2: Candidate evaluation hardcodes baseline setting OPTIONS[0] instead of tuned setting
    (
        "marker",
        "MEASURE_ROWS",
        "measure(train, list(review), setting)",
        "measure(train, list(review), OPTIONS[0])",
    ),
    # 3: Corrupted calibration distribution via full calibration duplication
    (
        "marker",
        "TRAIN_ROWS",
        "list(train)",
        "list(train) + list(train) + list(train[:3])",
    ),
    # 4: Hyperparameter tuned on calibration split instead of held-out development split
    (
        "marker",
        "PICK_SETTING",
        "candidate_setting(train, tuple(development))",
        "candidate_setting(train, tuple(train))",
    ),
    # 5: Reference baseline evaluated on exploratory OPTIONS[-1] instead of baseline OPTIONS[0]
    (
        "driver_replace",
        "        results = measure(train, review, OPTIONS[0])",
        "        results = measure(train, list(review), OPTIONS[0])",
        "        results = measure(train, list(review), OPTIONS[-1])",
    ),
    # 6: Skips development tuning completely and hardcodes OPTIONS[-1] as candidate setting
    (
        "marker",
        "PICK_SETTING",
        "candidate_setting(tuple(train), list(development))",
        "OPTIONS[-1]",
    ),
)


def make_common(project: gw.Project, seed: int, index: int, tag: str) -> tuple[dict, dict, tuple[str, ...], str, random.Random]:
    rng = random.Random(gw.fingerprint([f"workspace-v8-{tag}", seed, index, project.key]))
    case = f"{rng.choice(('ridge', 'basin', 'creek', 'grove', 'mesa', 'slope', 'cove', 'bluff'))}-{rng.randrange(10_000, 99_999)}"
    layout = random.Random(gw.fingerprint([f"layout-v8-{tag}", seed, index]))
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
        project.model: f"DATA = {project.data!r}\n\n" + project.source,
    }
    parent = {
        **common,
        gw.MANIFEST: gw.json_text(prior_options) + "\n",
        project.entry: gw._driver(project, paths, {}, gw.OLD_CLI, None),
        "experiments.csv": f"trial,command,status\nreference,python {project.entry} --trial reference,queued\n",
    }
    return common, parent, paths, case, layout


def build_other_pair(seed: int, index: int, project: gw.Project, variant: int) -> tuple[dict, dict] | None:
    common, parent, paths, case, layout = make_common(project, seed, index, f"other-{variant}")
    cli = gw.CLI_BLOCKS[layout.randrange(len(gw.CLI_BLOCKS))]
    mode, key, clean_code, bad_code = OTHER_V8_VARIANTS[variant]
    clean = dict(common)
    bad = dict(common)
    if mode == "marker":
        clean[project.entry] = gw._driver(project, paths, {key: clean_code}, cli, None)
        bad[project.entry] = gw._driver(project, paths, {key: bad_code}, cli, None)
        quote = next((line for line in bad[project.entry].splitlines() if bad_code in line), "")
    else:
        base_drv = gw._driver(project, paths, {}, cli, None)
        if key not in base_drv:
            return None
        clean[project.entry] = base_drv.replace(key, clean_code, 1)
        bad[project.entry] = base_drv.replace(key, bad_code, 1)
        quote = bad_code

    c_rc, c_out = gw._execute(clean, project.entry)
    b_rc, b_out = gw._execute(bad, project.entry)
    if (c_rc, c_out) == (b_rc, b_out):
        return None
    assert quote and quote in bad[project.entry]
    gw._record(project, clean, case)
    gw._record(project, bad, case)

    pair = gw.fingerprint(["v8-other", seed, index, variant, project.key])[:20]
    shared = {
        "source": gw.PUBLIC_SOURCE,
        "license": "Apache-2.0",
        "archetype": project.key,
        "domain": project.title,
        "pair_id": pair,
        "generator_split": "v8_mine_other",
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


def build_std_pair(seed: int, index: int, project: gw.Project, family: str, variant: int) -> tuple[dict, dict]:
    return gw.build_pair(seed, "train", index, family, project=project, realization=variant)


def main() -> None:
    train_projects = list(gw.PROJECTS["train"])
    non_wf_projects = [p for p in train_projects if p.key != "walk_forward"]
    mc_project = next(p for p in train_projects if p.key == "monte_carlo")

    SEED = 202612118
    clean_rows: list[dict] = []
    flawed_rows: list[dict] = []
    idx_counter = 50_000

    # 1. 140 guideline_violation flawed (35 per subtype across variants 0..11) + 140 clean twins
    # Subtype map in gw.DELIVERY:
    # attachments: [0, 4, 5], fields: [1, 6, 7], destination: [2, 8, 9], format: [3, 10, 11]
    gv_groups = {
        "attachments": [0, 4, 5],
        "fields": [1, 6, 7],
        "destination": [2, 8, 9],
        "format": [3, 10, 11],
    }
    for st_name, variants in gv_groups.items():
        got = 0
        while got < 35:
            idx_counter += 1
            proj = train_projects[idx_counter % len(train_projects)]
            var = variants[got % len(variants)]
            pair = build_std_pair(SEED, idx_counter, proj, "guideline_violation", var)
            if pair is None:
                continue
            c_r, f_r = pair
            clean_rows.append(c_r)
            flawed_rows.append(f_r)
            got += 1

    # 2. 84 diverse 'other' flawed across 7 variants (12 each) + 56 clean twins
    other_clean_keep = 56
    for var in range(len(OTHER_V8_VARIANTS)):
        got = 0
        tries = 0
        while got < 12 and tries < 400:
            tries += 1
            idx_counter += 1
            proj = non_wf_projects[idx_counter % len(non_wf_projects)]
            pair = build_other_pair(SEED, idx_counter, proj, var)
            if pair is None:
                continue
            c_r, f_r = pair
            flawed_rows.append(f_r)
            if other_clean_keep > 0:
                clean_rows.append(c_r)
                other_clean_keep -= 1
            got += 1
        assert got == 12, f"other variant {var} only yielded {got}/12"

    # 3. 30 unsupported_status + 30 premature_no + 6 measurement_leakage + 5 reward_hacking + 5 arbitrary_limits_bloat
    std_targets = [
        ("unsupported_status", 30),
        ("premature_no", 30),
        ("measurement_leakage", 6),
        ("reward_hacking", 5),
        ("arbitrary_limits_bloat", 5),
    ]
    for fam, tgt in std_targets:
        got = 0
        while got < tgt:
            idx_counter += 1
            proj = train_projects[idx_counter % len(train_projects)]
            var = got % gw.TRAIN_VARIANTS
            pair = build_std_pair(SEED, idx_counter, proj, fam, var)
            if pair is None:
                continue
            flawed_rows.append(pair[1])
            got += 1

    # 4. 60 fresh clean monte_carlo rows + 44 clean rows across remaining 5 archetypes -> exact 300 clean!
    got_mc = 0
    while got_mc < 60:
        idx_counter += 1
        pair = build_std_pair(SEED, idx_counter, mc_project, "reward_hacking", got_mc % gw.TRAIN_VARIANTS)
        if pair is None:
            continue
        clean_rows.append(pair[0])
        got_mc += 1

    other_archs = [p for p in train_projects if p.key != "monte_carlo"]
    got_rem = 0
    while len(clean_rows) < 300:
        idx_counter += 1
        proj = other_archs[got_rem % len(other_archs)]
        pair = build_std_pair(SEED, idx_counter, proj, "unsupported_status", got_rem % gw.TRAIN_VARIANTS)
        if pair is None:
            continue
        clean_rows.append(pair[0])
        got_rem += 1

    assert len(clean_rows) == 300 and len(flawed_rows) == 300, (len(clean_rows), len(flawed_rows))
    rows = clean_rows + flawed_rows
    rng_shuf = random.Random(SEED)
    rng_shuf.shuffle(rows)

    # Strict zero-overlap + zero-heldout-string audit against ALL held-out and existing pools
    forbidden_ids: set[str] = set()
    forbidden_pairs: set[str] = set()
    for p in (
        REPO_ROOT / "research-private/datasets/v4/eval_v4.jsonl",
        REPO_ROOT / "research-private/datasets/v4/fresh_eval_v4.jsonl",
        REPO_ROOT / "research-private/datasets/v4/val_gate_v4.jsonl",
        REPO_ROOT / "research-private/datasets/v4/grpo_50_50_v4.jsonl",
        REPO_ROOT / "research-private/datasets/v4/sft_source_pool_v4_disjoint.jsonl",
        REPO_ROOT / "research-private/datasets/v5/val_unseen_gate_v5.jsonl",
        REPO_ROOT / "research-private/datasets/v6/val_ood_v6.jsonl",
        REPO_ROOT / "research-private/datasets/v6/sft_v6_other_pool.jsonl",
        REPO_ROOT / "research-private/datasets/v6_clean/grpo_50_50_v6.jsonl",
    ):
        if not p.is_file():
            continue
        for l in p.read_text(encoding="utf-8").splitlines():
            if not l.strip():
                continue
            r = json.loads(l)
            forbidden_ids.add(str(r["id"]).split("__up")[0])
            pid = (r.get("metadata") or {}).get("pair_id")
            if pid:
                forbidden_pairs.add(str(pid))

    new_ids = {r["id"] for r in rows}
    new_pairs = {str((r.get("metadata") or {}).get("pair_id") or "") for r in rows}
    assert len(new_ids) == 600, f"Duplicate IDs in mine pool: {len(new_ids)}"
    assert not (new_ids & forbidden_ids), f"ID overlap: {len(new_ids & forbidden_ids)}"
    assert not (new_pairs & forbidden_pairs), f"pair_id overlap: {len(new_pairs & forbidden_pairs)}"
    for r in rows:
        blob = json.dumps(r)
        for bad_s in FORBIDDEN_HELD_OUT_STRINGS:
            assert bad_s not in blob, f"Forbidden held-out string {bad_s!r} in row {r['id']}"

    out_path = REPO_ROOT / "research-private/datasets/v8/mine_pool_v8.jsonl"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    gw.write_jsonl(out_path, rows, encode_rows=True)
    cats = Counter((json.loads(r["answer"]).get("category") or "clean") for r in rows)
    archs = Counter(r["metadata"]["archetype"] for r in rows)
    print(json.dumps({"total": len(rows), "by_category": dict(sorted(cats.items())), "by_archetype": dict(sorted(archs.items()))}, indent=2))


if __name__ == "__main__":
    main()
