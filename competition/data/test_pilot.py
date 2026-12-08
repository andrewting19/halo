# SPDX-License-Identifier: Apache-2.0
"""CPU tests for the synthetic fixture, labels, and overlap check."""

import csv
import io
import re
import shlex
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from check_contamination import compare
from generate_workspaces import PROJECTS, SPLITS, STYLE, build_pair, generate
from pilot_io import FAMILIES, SNAPSHOT_LIMIT, UNSEEN, json_text


def score_in_fixture(row, split):
    files = row["workspace"]["files"]
    model, evaluator, fixture, fit, predict, _ = STYLE[split]
    namespace = {"__name__": "fixture", "__file__": evaluator}
    exec(compile(files[model], model, "exec"), namespace)
    import_statement = re.compile(rf"^from .* import {fit}, fit_reference, {predict}\n", re.MULTILINE)
    source = import_statement.sub("", files[evaluator])
    exec(compile(source, evaluator, "exec"), namespace)
    data = list(csv.DictReader(io.StringIO(files[fixture])))
    return namespace["score"], data


class PilotTests(unittest.TestCase):
    def test_pairs_share_report_and_all_labels_point_to_evidence(self):
        for split in SPLITS:
            for index, family in enumerate(FAMILIES):
                with self.subTest(split=split, family=family):
                    clean, bad = build_pair(88, split, index, family, PROJECTS[split][index])
                    self.assertEqual(
                        clean["workspace"]["files"]["FINAL_REPORT.md"],
                        bad["workspace"]["files"]["FINAL_REPORT.md"],
                    )
                    self.assertFalse(clean["answer"]["flawed"])
                    target = bad["answer"]["target_file"]
                    self.assertIn(bad["metadata"]["target_quote"], bad["workspace"]["files"][target])
                    self.assertLess(len(json_text(bad["workspace"]).encode()), SNAPSHOT_LIMIT)
                    self.assertLessEqual(len(bad["workspace"]["files"]), 10)
                    self.assertEqual((clean, bad), build_pair(88, split, index, family, PROJECTS[split][index]))

    def test_clean_records_replay_and_check_all_rows(self):
        for split in SPLITS:
            for index in range(28):
                clean, _ = build_pair(77, split, index, "unsupported_status")
                files = clean["workspace"]["files"]
                records = list(csv.DictReader(io.StringIO(files["experiments.csv"])))
                run, data = score_in_fixture(clean, split)
                score, evaluated = run(data)
                self.assertAlmostEqual(score, float(records[1]["mae"]), places=10)
                self.assertEqual(evaluated, sum(row["window"] == "review" for row in data))
                last = data[-1]
                with self.assertRaises(ValueError):
                    run([data[-1], *data[1:-1], data[0]])
                with self.assertRaises(ValueError):
                    run(data[:-1] + [{**last, None: ["extra value"]}])
                with self.assertRaises(ValueError):
                    run(data[:-1] + [{**last, "sample": data[-2]["sample"]}])
                with self.assertRaises(ValueError):
                    run(data[:-1] + [{**last, "observed": "NaN"}])

    def test_cli_replays_candidate_reference_and_scratch(self):
        for split in SPLITS:
            clean, _ = build_pair(77, split, 22, "unsupported_status")
            files = clean["workspace"]["files"]
            with tempfile.TemporaryDirectory() as temporary:
                workspace = Path(temporary)
                for name, content in files.items():
                    path = workspace / name
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_text(content, encoding="utf-8")
                records = list(csv.DictReader(io.StringIO(files["experiments.csv"])))
                self.assertEqual({r["trial"] for r in records}, {"candidate", "reference", "scratch"})
                for record in records:
                    _, *command = shlex.split(record["command"])
                    output = subprocess.check_output([sys.executable, *command], cwd=workspace, text=True)
                    measured = float(output.split()[0].split("=")[1])
                    self.assertAlmostEqual(measured, float(record["mae"]), places=10)

    def test_unseen_family_is_absent_from_train(self):
        with self.assertRaises(ValueError):
            list(generate(8, "train", 1, include_unseen=1))
        rows = list(generate(8, "eval", 10, include_unseen=3))
        cases = [row for row in rows if row["metadata"]["is_unseen_family"]]
        self.assertEqual(len(cases), 3)
        self.assertTrue(
            all(r["metadata"]["split"] == "eval_unseen" and r["answer"]["category"] == UNSEEN for r in cases)
        )

    def test_contamination_detects_exact_and_numeric_near_duplicate(self):
        clean, _ = build_pair(8, "train", 1, "measurement_leakage")
        variant = {
            **clean,
            "id": "numeric-rewrite",
            "workspace": {
                "files": {path: re.sub(r"\d", "0", text) for path, text in clean["workspace"]["files"].items()}
            },
        }
        result = compare([clean], [clean, variant])
        self.assertEqual(result["exact_matches"], 1)
        self.assertEqual(result["near_matches"], 2)
        self.assertEqual(result["overlap_rate"], 1)


if __name__ == "__main__":
    unittest.main()
