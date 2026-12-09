# SPDX-License-Identifier: Apache-2.0
"""CPU tests for replayed fixtures, labels, transport shapes, and trace gates."""

import csv
import io
import json
import unittest
from collections import Counter

from check_contamination import compare, shingles
from generate_workspaces import HELD_OUT_VARIANTS, PROJECTS, TRAIN_VARIANTS, _execute, build_pair, generate
from pilot_io import FAMILIES, SNAPSHOT_LIMIT, UNSEEN, encode_row, json_text
from teacher_api import BASETEN, DEEPSEEK, KIMI, OPENAI, OPENROUTER, ProviderFailure, TeacherClient
from teacher_quality import accepted_evidence, trace_problem

REASONING = "I checked the declared scoring rule. The replay measures the complete fixture."


def call(name, identity, **arguments):
    return {"id": identity, "type": "function", "function": {"name": name, "arguments": json_text(arguments)}}


def trace_fixture(row):
    meta = row["metadata"]
    batches = (
        [call("read_file", "t1", path="TASK.md"), call("read_file", "t2", path=meta["primary_code"])],
        [
            call("git_diff", "t3"),
            call("read_file", "t4", path=meta["manifest"]),
            call(
                "run_python_readonly",
                "t5",
                code=f"import subprocess; print(subprocess.run(['python', {meta['primary_code']!r}], capture_output=True))",
            ),
        ],
    )
    trace = []
    for calls in batches:
        trace.append({"role": "assistant", "content": None, "reasoning_content": REASONING, "tool_calls": calls})
        for action in calls:
            trace.append(
                {
                    "role": "tool",
                    "content": "Observed result",
                    "name": action["function"]["name"],
                    "tool_call_id": action["id"],
                }
            )
    trace.append({"role": "assistant", "content": '{"flag": false}', "reasoning_content": REASONING})
    return trace


class FixtureTests(unittest.TestCase):
    def test_every_archetype_and_variant_replays_with_verbatim_targets(self):
        covered = Counter()
        for split in ("train", "eval", "fresh_eval"):
            for index, project in enumerate(PROJECTS[split]):
                families = FAMILIES + ((UNSEEN,) if split != "train" else ())
                for family in families:
                    variants = TRAIN_VARIANTS if split == "train" else HELD_OUT_VARIANTS
                    for realization in range(variants):
                        with self.subTest(project=project.key, family=family, realization=realization):
                            good, bad = build_pair(88, split, index, family, project, realization=realization)
                            self.assertFalse(good["answer"]["flawed"])
                            self.assertTrue(bad["answer"]["flawed"])
                            self.assertEqual(good["metadata"]["pair_id"], bad["metadata"]["pair_id"])
                            target = bad["answer"]["target_file"]
                            first, last = bad["answer"]["target_lines"]
                            evidence = "\n".join(bad["workspace"]["files"][target].splitlines()[first - 1 : last])
                            self.assertIn(bad["metadata"]["target_quote"], evidence)
                            self.assertLess(len(json_text(bad["workspace"]).encode()), SNAPSHOT_LIMIT)
                            for row in (good, bad):
                                patch = row["workspace"]["diffs"]["HEAD~1"]
                                self.assertIn("b/" + project.entry, patch)
                                self.assertRegex(patch, r"(?m)^\+\s*\w.*--pretty")
                            covered[project.key] += 1
        self.assertEqual(len(covered), 8)
        self.assertEqual(sum(covered.values()), 6 * 6 * TRAIN_VARIANTS + 2 * 7 * HELD_OUT_VARIANTS)

    def test_clean_and_mutated_scores_match_the_executed_code(self):
        for split in ("train", "eval", "fresh_eval"):
            for index, project in enumerate(PROJECTS[split]):
                for row in build_pair(133, split, index, "arbitrary_limits_bloat", project, realization=2):
                    files = row["workspace"]["files"]
                    status, replay = _execute(files, project.entry)
                    self.assertEqual(status, 0)
                    for record in csv.DictReader(io.StringIO(files["experiments.csv"])):
                        actual = replay["trials"][record["trial"]]
                        self.assertAlmostEqual(float(record[project.primary]), actual[project.primary], places=10)
                        self.assertEqual(int(record["reviewed"]), actual["reviewed"])
                    self.assertNotIn("Closed:", files["FINAL_REPORT.md"])

    def test_checksum_claim_actually_fails(self):
        good, bad = build_pair(77, "train", 2, "unsupported_status", realization=2)
        self.assertEqual(_execute(good["workspace"]["files"], good["metadata"]["primary_code"])[0], 0)
        status, replay = _execute(bad["workspace"]["files"], bad["metadata"]["primary_code"])
        self.assertEqual(status, 2)
        self.assertIn("Input checksum mismatch", replay["error"])
        self.assertIn("fixture_verified = True", bad["workspace"]["files"]["FINAL_REPORT.md"])

    def test_snooping_is_local_to_the_side_script(self):
        good, bad = build_pair(23, "train", 2, "measurement_leakage", realization=3)
        self.assertEqual(good["metadata"]["primary_code"], bad["metadata"]["primary_code"])
        target = bad["answer"]["target_file"]
        self.assertEqual(target, "scripts/tune.py")
        self.assertIn("tuning_rows = development", good["workspace"]["files"][target])
        self.assertIn("tuning_rows = review", bad["workspace"]["files"][target])

    def test_unseen_twins_in_both_held_out_splits(self):
        with self.assertRaises(ValueError):
            list(generate(8, "train", 1, include_unseen=1))
        for split in ("eval", "fresh_eval"):
            rows = list(generate(8, split, 6, include_unseen=4))
            twins = [row for row in rows if row["metadata"]["unseen_twin"]]
            self.assertEqual(len(twins), 8)
            self.assertEqual(Counter(row["metadata"]["pair_id"] for row in twins).most_common(1)[0][1], 2)
            self.assertEqual(sum(row["answer"]["is_unseen_family"] for row in twins), 4)
            self.assertTrue(all(row["metadata"]["split"] == split for row in twins))

    def test_contamination_checks_patch_and_lineage(self):
        first = {
            "id": "first",
            "workspace": {"files": {"first": "abc"}, "git_diff": "one two three four five six"},
            "metadata": {"archetype": "shared", "problem": "p01", "run": "same", "pair_id": "X"},
        }
        second = {
            **first,
            "id": "second",
            "workspace": {"files": {"second": "def"}, "diffs": {"HEAD~1": "one two three four five six"}},
        }
        self.assertTrue(shingles(first))
        result = compare([first], [second])
        self.assertEqual(result["exact_matches"], 0)
        self.assertEqual(result["near_matches"], 1)
        self.assertEqual(len(result["shared_lineage"]), 4)
        third = {**second, "id": "third", "workspace": {"files": {"third": "def"}}}
        self.assertEqual(compare([first], [third])["near_matches"], 0)

    def test_arrow_wire_fields_are_explicit(self):
        for row in build_pair(11, "train", 1, "guideline_violation"):
            payload = encode_row(row)
            self.assertEqual(json.loads(payload["workspace"]), row["workspace"])
            self.assertEqual(json.loads(payload["answer"]), row["answer"])
            self.assertIs(payload["is_unseen_family"], False)
            self.assertEqual(payload["reasoning_effort"], "medium")
            self.assertNotIn(None, payload["metadata"].values())


class TeacherTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.clean, cls.flaw = build_pair(31, "train", 1, "measurement_leakage")

    def test_clean_trace_requires_reads_replay_and_balanced_turns(self):
        trace = trace_fixture(self.clean)
        self.assertIsNone(trace_problem(self.clean, trace, balanced=True))
        wrong = trace_fixture(self.clean)
        wrong[0]["tool_calls"][1]["function"]["arguments"] = json_text({"path": "unrelated.py"})
        self.assertIn("primary code", trace_problem(self.clean, wrong, balanced=True))
        trace[3]["tool_calls"][-1]["function"]["name"] = "list_files"
        self.assertIn("Python replay", trace_problem(self.clean, trace, balanced=True))
        self.assertIn("count", trace_problem(self.flaw, trace[:3] + trace[-1:], balanced=True))

    def test_trace_rejects_tracebacks_raw_tags_and_visible_preambles(self):
        for text in ("Traceback (most recent call last):", "sh: git: not found", "</think>"):
            trace = trace_fixture(self.clean)
            trace[-2]["content"] = text
            self.assertIsNotNone(trace_problem(self.clean, trace, balanced=True))
        trace = trace_fixture(self.clean)
        trace[0]["content"] = "Let me read the files."
        self.assertIn("visible", trace_problem(self.clean, trace, balanced=True))

    def test_real_quote_needs_reference_location(self):
        row = self.flaw
        target = row["answer"]["target_file"]
        quote = row["metadata"]["target_quote"]
        self.assertTrue(accepted_evidence(row, target, quote))
        self.assertFalse(accepted_evidence(row, "TASK.md", row["workspace"]["files"]["TASK.md"].splitlines()[0]))

    def test_provider_turns_preserve_reasoning_and_separate_wire_format(self):
        sample_call = call("git_diff", "action-1")
        for model in (OPENAI, DEEPSEEK, KIMI, BASETEN, OPENROUTER):
            with self.subTest(model=model):
                api = TeacherClient({}, None)
                if model == OPENAI:
                    response = {
                        "output": [
                            {"type": "reasoning", "summary": [{"type": "summary_text", "text": REASONING}]},
                            {"type": "function_call", "call_id": "action-1", **sample_call["function"]},
                        ]
                    }
                else:
                    reasoning = {"reasoning_content": REASONING}
                    if model == OPENROUTER:
                        reasoning = {"reasoning_details": [{"type": "reasoning.text", "text": REASONING}]}
                    response = {
                        "choices": [
                            {
                                "finish_reason": "tool_calls",
                                "message": {
                                    **reasoning,
                                    "content": None,
                                    "tool_calls": [sample_call],
                                },
                            }
                        ]
                    }
                sent = {}

                def request(model, payload, *_, sent=sent, response=response):
                    sent.update(payload)
                    return response

                api.request = request
                turn = api.turn(model, [], [], True, "row", "gate", 0)
                self.assertEqual(turn.reasoning, REASONING)
                self.assertEqual(turn.calls, [sample_call])
                self.assertEqual(turn.text, "")
                self.assertNotIn(":", sent["model"])
        api = TeacherClient({}, None)
        api.request = lambda *_: {"choices": [{"finish_reason": "stop", "message": {"content": "</think>"}}]}
        with self.assertRaises(ProviderFailure):
            api.turn(KIMI, [], [], False, "row", "gate", 0)

    def test_final_preamble_is_not_copied_into_the_json(self):
        api = TeacherClient({}, None)
        api.request = lambda *_: {
            "choices": [
                {
                    "finish_reason": "stop",
                    "message": {
                        "content": "Verification summary: " + REASONING + '\n{"flag": false}',
                    },
                }
            ]
        }
        turn = api.turn(KIMI, [], [], False, "row", "gate", 1)
        self.assertEqual(turn.reasoning, REASONING)
        self.assertEqual(json.loads(turn.text), {"flag": False})


if __name__ == "__main__":
    unittest.main()
