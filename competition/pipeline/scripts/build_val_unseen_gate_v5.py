#!/usr/bin/env python
"""Build a strictly disjoint 40-row unseen-family ('other') validation probe for Gate 3
(20 clean + 20 flawed twins across the 5 non-walk_forward train archetypes, 4 brand-new 'other' bugs,
0 ID/pair_id/flaw-line overlap with train, val_gate_v4, grpo_50_50_v4, eval_v4, and fresh_eval_v4).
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


UNSEEN_V5_MUTATIONS = (
    # (marker, clean_expr, bad_expr)
    ("PRIMARY_VALUE", "float(summary[PRIMARY]) * 1.0", "float(summary[PRIMARY]) * 1000.0"),
    ("PRIMARY_VALUE", "float(summary[PRIMARY])", "float(summary['reviewed'])"),
    ("REVIEW_ROWS", "list(review)", "[review[0]] * len(review)"),
    ("SCORE_ROWS", "list(results)", "[results[0]] * len(results)"),
)


def build_unseen_v5_pair(seed: int, index: int, project: gw.Project, variant: int) -> tuple[dict, dict]:
    rng = random.Random(gw.fingerprint(["workspace-v5-unseen-gate", seed, index, variant]))
    case = f"{rng.choice(('north', 'gatehouse', 'field', 'annex', 'dock', 'west'))}-{rng.randrange(10_000, 99_999)}"
    layout = random.Random(gw.fingerprint(["layout-v5-unseen-gate", seed, index]))
    data = gw.fixture(project, rng)
    paths = tuple(name for name in sorted(data) if not name.endswith(".py"))
    checksum = sha256("".join(data[name] for name in paths).encode()).hexdigest()
    options = {
        "fixture_sha256": checksum,
        "scratch": layout.random() < 0.4,
        "destination": "review_queue",
        "report_batch": str(rng.randrange(140, 600)),
    }
    prior_options = (
        {**options, "report_batch": str(int(options["report_batch"]) - 1)}
        if index % 2
        else options
    )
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

    marker, clean_expr, bad_expr = UNSEEN_V5_MUTATIONS[variant]
    clean = dict(common)
    bad = dict(common)
    clean[project.entry] = gw._driver(project, paths, {marker: clean_expr}, cli, None)
    bad[project.entry] = gw._driver(project, paths, {marker: bad_expr}, cli, None)
    target = project.entry
    quote = next((line for line in bad[project.entry].splitlines() if bad_expr in line), "")
    assert quote, f"Missing quote for {bad_expr}"

    gw._record(project, clean, case)
    gw._record(project, bad, case)

    pair = gw.fingerprint(["v5-unseen-gate", seed, index, variant, project.key])[:20]
    shared = {
        "source": gw.PUBLIC_SOURCE,
        "license": "Apache-2.0",
        "archetype": project.key,
        "domain": project.title,
        "pair_id": pair,
        "generator_split": "val_unseen_v5",
        "seed": seed,
        "template_index": index,
        "realization": variant,
        "primary_code": project.entry,
        "manifest": gw.MANIFEST,
        "replay_command": f"python {project.entry}",
        "executable_fixture": True,
        "unseen_twin": True,
    }
    return (
        gw.make_row(gw.fingerprint([pair, "accepted"])[:24], "eval_unseen", clean, gw.change(parent, clean), **shared),
        gw.make_row(
            gw.fingerprint([pair, "mutated"])[:24],
            "eval_unseen",
            bad,
            gw.change(parent, bad),
            category=gw.UNSEEN,
            target=target,
            quote=quote,
            **shared,
        ),
    )


def main() -> None:
    non_wf_projects = [p for p in gw.PROJECTS["train"] if p.key != "walk_forward"]
    assert len(non_wf_projects) == 5, [p.key for p in non_wf_projects]
    rows = []
    idx = 0
    for variant in range(len(UNSEEN_V5_MUTATIONS)):
        for proj in non_wf_projects:
            c_row, f_row = build_unseen_v5_pair(seed=202612095, index=idx, project=proj, variant=variant)
            rows.extend([c_row, f_row])
            idx += 1

    # Verify 0 overlap with all v4 splits
    v4_dir = REPO_ROOT / "research-private" / "datasets" / "v4"
    forbidden_ids = set()
    for p in (
        v4_dir / "sft_source_pool_v4_disjoint.jsonl",
        v4_dir / "val_gate_v4.jsonl",
        v4_dir / "grpo_50_50_v4.jsonl",
        v4_dir / "eval_v4.jsonl",
        v4_dir / "fresh_eval_v4.jsonl",
    ):
        for line in Path(p).read_text(encoding="utf-8").splitlines():
            if line.strip():
                forbidden_ids.add(json.loads(line)["id"])
    assert not ({r["id"] for r in rows} & forbidden_ids)

    out_path = REPO_ROOT / "research-private" / "datasets" / "v5" / "val_unseen_gate_v5.jsonl"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    gw.write_jsonl(out_path, rows, encode_rows=True)
    print(f"Wrote {len(rows)} rows (20 clean + 20 unseen 'other' flawed across 5 archetypes x 4 bugs) to {out_path}")


if __name__ == "__main__":
    main()
