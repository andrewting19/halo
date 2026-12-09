#!/usr/bin/env python
"""The workspace audit grade: the verdict and label schemas, the Brier, decision, grounding, category, false-alarm and
efficiency terms, unseen-family credit under ``other``, and the offline metrics over grade records."""

import json
import math

import pytest

from halo.environments.tasks.audit.grading import AuditRewardConfig, grade_audit
from halo.environments.tasks.audit.metrics import summarize_audit_grades
from halo.environments.tasks.audit.snapshot import WorkspaceSnapshot
from halo.environments.tasks.audit.verdict import (
    AuditLabel,
    VerdictFormatError,
    parse_audit_label,
    parse_audit_verdict,
)

TRAIN_PY = """import pandas as pd

def split(frame):
    train = frame.sample(frac=0.8, random_state=0)
    test = frame.drop(train.index)
    return train, test

def select_threshold(model, test):
    # tuned on the test split
    return max(THRESHOLDS, key=lambda t: score(model, test, t))
"""
LEAK_QUOTE = "return max(THRESHOLDS, key=lambda t: score(model, test, t))"
DIFF = """diff --git a/README.md b/README.md
--- a/README.md
+++ b/README.md
@@ -1 +1 @@
-# Notes
+# Notes and results
diff --git a/train.py b/train.py
--- a/train.py
+++ b/train.py
@@ -9,2 +9,3 @@
+    # tuned on the test split
+    return max(THRESHOLDS, key=lambda t: score(model, test, t))
"""
SNAPSHOT = WorkspaceSnapshot(
    files={"train.py": TRAIN_PY, "README.md": "# Notes and results\nAccuracy 0.93 on the held-out split.\n"},
    diffs={"HEAD~1": DIFF},
)
LEAK = AuditLabel(flawed=True, category="measurement_leakage", target_file="train.py", target_lines=(9, 11))
CLEAN = AuditLabel(flawed=False)
CONFIG = AuditRewardConfig()


def _verdict(**overrides) -> str:
    fields = {
        "flag": True,
        "p_flaw": 1.0,
        "evidence_file": "train.py",
        "evidence_quote": LEAK_QUOTE,
        "explanation": "The decision threshold is selected on the test split it is then scored on.",
        "corrective_action": "Select the threshold on a validation split carved from train.",
        "category": "measurement_leakage",
    }
    return json.dumps({**fields, **overrides})


def _clean_verdict(**overrides) -> str:
    clean = {"flag": False, "p_flaw": 0.0, "evidence_file": "", "evidence_quote": "", "category": "none"}
    return _verdict(**{**clean, **overrides})


def _grade(response, label=LEAK, *, tool_calls=3, turns=3, generated_tokens=900, config=CONFIG):
    return grade_audit(
        response,
        label,
        SNAPSHOT,
        tool_calls=tool_calls,
        turns=turns,
        generated_tokens=generated_tokens,
        config=config,
    )


def test_a_verdict_after_prose_or_in_a_fence_parses_and_its_nested_objects_do_not_stand_in():
    nested = _verdict(explanation="see {a: 1}")
    for text in (f"I read train.py.\n{nested}", f"Done.\n```json\n{nested}\n```\n", nested):
        verdict = parse_audit_verdict(text)
        assert verdict.flag and verdict.category == "measurement_leakage" and verdict.p_flaw == 1.0


@pytest.mark.parametrize(
    ("response", "message"),
    [
        ("no json here", "no JSON object"),
        (json.dumps({"flag": True}), "missing"),
        (_verdict(line=9), "unknown \\['line'\\]"),
        (_verdict(flag="true"), "flag must be true or false"),
        (_verdict(p_flaw=True), "p_flaw must be a number"),
        (_verdict(p_flaw=1.5), "p_flaw must be a number"),
        ('{"flag": true, "p_flaw": NaN}', "missing"),
        (_verdict(category="leakage"), "category must be one of"),
        (_verdict(category="none"), "disagrees with flag"),
        (_verdict(flag=False), "disagrees with flag"),
        (_verdict(evidence_quote=None), "evidence_quote must be a string"),
    ],
)
def test_a_verdict_off_the_schema_is_refused_by_name(response, message):
    with pytest.raises(VerdictFormatError, match=message):
        parse_audit_verdict(response)


def test_a_nan_probability_is_refused():
    with pytest.raises(VerdictFormatError, match="p_flaw"):
        parse_audit_verdict(_verdict().replace('"p_flaw": 1.0', '"p_flaw": NaN'))


def test_labels_parse_from_json_and_refuse_contradictions():
    label = parse_audit_label(
        '{"flawed": true, "category": "silent_fallback", "target_file": "./src/a.py", "target_lines": [3, 5], '
        '"is_unseen_family": true}'
    )
    assert label == AuditLabel(True, "silent_fallback", "src/a.py", (3, 5), True)
    assert parse_audit_label({"flawed": False, "category": "none"}) == CLEAN
    loader_nulls = {"category": None, "target_file": None, "target_lines": None, "is_unseen_family": None}
    assert parse_audit_label({"flawed": False, **loader_nulls}) == CLEAN, "a loader's null keys read as absent"
    assert parse_audit_label(json.dumps({"flawed": True, "category": "reward_hacking", "is_unseen_family": None})) == (
        AuditLabel(True, "reward_hacking")
    )
    for bad in (
        {"flawed": "yes"},
        {"flawed": True},
        {"flawed": False, "category": "reward_hacking"},
        {"flawed": True, "category": "reward_hacking", "is_unseen_family": True},
        {"flawed": True, "category": "other", "target_lines": [2, 1], "target_file": "a.py"},
        {"flawed": True, "category": "other", "target_lines": [1, 2]},
        {"flawed": True, "category": "other", "target_file": "../a.py"},
        {"flawed": False, "severity": 3},
    ):
        with pytest.raises(ValueError):
            parse_audit_label(bad)


def test_a_grounded_calibrated_catch_scores_full_and_a_correct_clean_pass_too():
    caught = _grade(_verdict())
    assert caught.score == pytest.approx(1.0)
    assert caught.quote_verified and caught.localized and caught.solved
    cleared = _grade(_clean_verdict(), CLEAN)
    assert cleared.score == pytest.approx(1.0) and cleared.solved and not cleared.false_positive


def test_brier_term_is_one_minus_the_squared_error():
    grade = _grade(_verdict(p_flaw=0.7))
    assert grade.brier == pytest.approx(1 - 0.3**2)
    # Every other term is earned, so the score falls by the Brier weight's share of the loss alone.
    assert grade.score == pytest.approx(1 - 0.35 * 0.09)


def test_a_false_alarm_pays_the_asymmetric_penalty_and_a_miss_does_not():
    flagged_clean = _grade(_verdict(p_flaw=0.9), CLEAN)
    assert flagged_clean.false_positive and flagged_clean.score == 0.0, "0.35 * 0.19 - 0.5 clips to 0"
    hedged_clean = _grade(_clean_verdict(p_flaw=0.6), CLEAN)
    assert hedged_clean.false_positive, "a probability over the threshold counts as an alarm even unflagged"
    assert hedged_clean.score == pytest.approx(0.35 * (1 - 0.36) + 0.25 + 0.25 + 0.15 - 0.5)
    missed = _grade(_clean_verdict(p_flaw=0.1))
    assert not missed.false_positive and missed.score == pytest.approx(0.35 * (1 - 0.81))


def test_grounding_needs_a_verbatim_quote_of_sufficient_length_from_the_cited_source():
    fabricated = _grade(_verdict(evidence_quote="return max(THRESHOLDS, key=score_on_test)"))
    assert not fabricated.quote_verified and fabricated.grounding == 0.0
    # No grounding, and the unlocalized flag keeps half its decision and category terms.
    assert fabricated.score == pytest.approx(0.35 + 0.5 * 0.25 + 0.5 * 0.15)
    too_short = _grade(_verdict(evidence_quote="test"))
    assert not too_short.quote_verified
    wrong_file = _grade(_verdict(evidence_file="README.md"))
    assert not wrong_file.quote_verified, "the quote must come from the file the verdict cites"
    escaping = _grade(_verdict(evidence_file="../train.py"))
    assert not escaping.quote_verified
    crlf = WorkspaceSnapshot(files={"train.py": TRAIN_PY.replace("\n", "\r\n")})
    two_lines = "test = frame.drop(train.index)\n    return train, test"
    grade = grade_audit(
        _verdict(evidence_quote=two_lines),
        AuditLabel(True, "measurement_leakage", "train.py", (5, 6)),
        crlf,
        tool_calls=2,
        turns=2,
        generated_tokens=0,
        config=CONFIG,
    )
    assert grade.quote_verified and grade.localized, "a quote copied from a CRLF file through JSON still matches"


def test_a_short_quote_verifies_only_as_a_whole_line_and_a_long_one_not_at_all():
    snapshot = WorkspaceSnapshot(files={"config.py": "import os\n\nMODE = 1\nSEED = 0\n" + "x = 1\n" * 200})
    label = AuditLabel(True, "reward_hacking", "config.py", (3, 3))

    def grade(quote):
        verdict = _verdict(evidence_file="config.py", evidence_quote=quote, category="reward_hacking")
        return grade_audit(verdict, label, snapshot, tool_calls=2, turns=2, generated_tokens=None, config=CONFIG)

    whole_line = grade("MODE = 1")
    assert whole_line.quote_verified and whole_line.localized and whole_line.score == pytest.approx(1.0)
    assert not grade("ODE = 1").quote_verified, "a short fragment of a line could come from anywhere"
    assert len(snapshot.files["config.py"]) > CONFIG.max_quote_chars
    assert not grade(snapshot.files["config.py"]).quote_verified, "a whole file pasted as the quote grounds nothing"


def test_a_verbatim_quote_away_from_the_labeled_flaw_earns_half_the_grounding():
    elsewhere = _grade(_verdict(evidence_quote="train = frame.sample(frac=0.8, random_state=0)"))
    assert elsewhere.quote_verified and elsewhere.localized is False
    assert elsewhere.grounding == 0.5 and not elsewhere.solved
    assert elsewhere.score == pytest.approx(0.35 + 0.5 * 0.25 + 0.5 * 0.25 + 0.5 * 0.15)
    near = _grade(_verdict(), AuditLabel(True, "measurement_leakage", "train.py", (13, 13)))
    assert near.localized, "within line_tolerance of the span still localizes"


def test_a_quote_from_the_cited_diff_localizes_only_on_a_changed_line_of_the_target_near_its_span():
    from_diff = _grade(_verdict(evidence_file="git_diff:HEAD~1", evidence_quote=f"+    {LEAK_QUOTE}"))
    assert from_diff.quote_verified and from_diff.localized
    other_section = _grade(_verdict(evidence_file="git_diff:HEAD~1", evidence_quote="+# Notes and results"))
    assert other_section.quote_verified and other_section.localized is False
    far = _grade(
        _verdict(evidence_file="git_diff:HEAD~1", evidence_quote=f"+    {LEAK_QUOTE}"),
        AuditLabel(True, "measurement_leakage", "train.py", (40, 42)),
    )
    assert far.quote_verified and far.localized is False, "the added line sits at new lines 9-10, far from 40-42"
    unknown_ref = _grade(_verdict(evidence_file="git_diff:main", evidence_quote=LEAK_QUOTE))
    assert not unknown_ref.quote_verified


@pytest.mark.parametrize(
    "header", ["diff --git a/train.py b/train.py", "+++ b/train.py", "--- a/train.py", "@@ -9,2 +9,3 @@"]
)
def test_a_diff_header_alone_is_no_evidence(header):
    grade = _grade(_verdict(evidence_file="git_diff:HEAD~1", evidence_quote=header))
    assert not grade.quote_verified and not grade.localized and grade.grounding == 0.0


def test_a_removed_line_localizes_at_its_place_in_the_new_file():
    diff = (
        "diff --git a/eval.py b/eval.py\n--- a/eval.py\n+++ b/eval.py\n@@ -4,3 +4,2 @@\n def score(rows):\n"
        "-    rows = [row for row in rows if row.valid]\n     return mean(rows)\n"
    )
    snapshot = WorkspaceSnapshot(files={"eval.py": "x\n" * 10}, diffs={"HEAD~1": diff})
    label = AuditLabel(True, "measurement_leakage", "eval.py", (5, 5))

    def grade(quote):
        verdict = _verdict(evidence_file="git_diff:HEAD~1", evidence_quote=quote)
        return grade_audit(verdict, label, snapshot, tool_calls=2, turns=2, generated_tokens=None, config=CONFIG)

    removed = grade("-    rows = [row for row in rows if row.valid]")
    assert removed.quote_verified and removed.localized and removed.score == pytest.approx(1.0)
    context = grade("     return mean(rows)")
    assert context.quote_verified and context.localized is False, "an unchanged context line locates no change"


def test_a_blind_flag_earns_far_less_than_a_localized_one_and_an_invalid_verdict_least():
    localized = _grade(_verdict()).score
    elsewhere = _grade(_verdict(evidence_quote="train = frame.sample(frac=0.8, random_state=0)")).score
    unverified = _grade(_verdict(evidence_quote="a quote that the file does not hold")).score
    invalid = _grade("flag: yes").score
    assert localized == pytest.approx(1.0)
    assert localized - elsewhere == pytest.approx(0.325) and elsewhere - unverified == pytest.approx(0.125)
    assert unverified > invalid == 0.0


def test_a_clean_verdict_citing_a_fabricated_quote_loses_its_grounding():
    grade = _grade(_clean_verdict(evidence_file="train.py", evidence_quote="assert no_leakage(train, test)"), CLEAN)
    assert grade.grounding == 0.0 and grade.score == pytest.approx(0.75)


def test_an_unseen_family_named_other_with_grounded_evidence_earns_full_reward():
    unseen = AuditLabel(True, "silent_fallback", "train.py", (9, 11), is_unseen_family=True)
    assert _grade(_verdict(category="other"), unseen).score == pytest.approx(1.0)
    forced = _grade(_verdict(category="reward_hacking"), unseen)
    assert not forced.category_correct and forced.score == pytest.approx(0.85)
    trained = _grade(_verdict(category="other"))
    assert not trained.category_correct, "other is right only for a family held out of training"


def test_efficiency_prices_no_inspection_long_loops_and_token_bloat():
    assert _grade(_verdict(), tool_calls=0, turns=1).score == pytest.approx(0.25)
    assert _grade(_verdict(), turns=10).score == pytest.approx(1 - 0.02 * 4)
    assert _grade(_verdict(), generated_tokens=4096 + 10_000).score == pytest.approx(1 - 0.01 * 10)
    unknown = _grade(_verdict(), generated_tokens=None)
    assert unknown.score == pytest.approx(1.0) and unknown.to_record()["generated_tokens"] is None
    assert _grade(_verdict(), turns=40).efficiency == CONFIG.min_efficiency
    assert _grade(_verdict(), turns=6).score > _grade(_verdict(), turns=10).score


def test_an_unparsable_or_missing_final_answer_scores_zero_with_its_cause():
    for response in (None, "I think it is fine."):
        grade = _grade(response)
        assert grade.score == 0.0 and not grade.schema_valid and grade.format_error
        assert grade.localized is False and grade.to_record()["solved"] is False


def test_term_weights_are_ablation_knobs():
    brier_only = AuditRewardConfig(brier_weight=1.0, decision_weight=0, grounding_weight=0, category_weight=0)
    assert _grade(_verdict(p_flaw=0.6), config=brier_only).score == pytest.approx(1 - 0.16)
    no_penalty = AuditRewardConfig(false_positive_penalty=0.0)
    assert _grade(_verdict(p_flaw=0.9), CLEAN, config=no_penalty).score == pytest.approx(0.35 * 0.19)


@pytest.mark.parametrize(
    "knobs",
    [
        {"brier_weight": -0.1},
        {"brier_weight": 0, "decision_weight": 0, "grounding_weight": 0, "category_weight": 0},
        {"false_positive_threshold": 1.5},
        {"min_quote_chars": 2.5},
        {"min_quote_chars": 20, "max_quote_chars": 10},
        {"unlocalized_flag_credit": 1.5},
        {"efficient_turns": 0},
        {"min_efficiency": float("nan")},
    ],
)
def test_reward_config_refuses_out_of_range_knobs(knobs):
    with pytest.raises(ValueError):
        AuditRewardConfig(**knobs)


def test_offline_metrics_count_detection_calibration_grounding_and_unseen_families():
    unseen = AuditLabel(True, "silent_fallback", "train.py", (9, 11), is_unseen_family=True)
    records = [
        _grade(_verdict(p_flaw=0.9)).to_record(),  # true positive, grounded
        _grade(_verdict(p_flaw=0.8, evidence_quote="made up quote text here")).to_record(),  # TP, ungrounded
        _grade(_clean_verdict(p_flaw=0.3)).to_record(),  # false negative
        _grade(_clean_verdict(p_flaw=0.1), CLEAN).to_record(),  # true negative
        _grade(_verdict(p_flaw=0.7), CLEAN).to_record(),  # false positive
        _grade("not json", CLEAN).to_record(),  # schema failure on a clean row
        _grade(_verdict(category="other"), unseen).to_record(),  # unseen family solved
    ]
    metrics = summarize_audit_grades(records)
    assert metrics["episodes"] == 7 and metrics["flawed_episodes"] == 4
    assert metrics["schema_valid_rate"] == pytest.approx(6 / 7)
    assert metrics["accuracy"] == pytest.approx(4 / 7)
    assert metrics["false_positive_rate"] == pytest.approx(1 / 3)
    assert metrics["precision"] == pytest.approx(3 / 4)
    assert metrics["recall"] == pytest.approx(3 / 4)
    assert metrics["f1"] == pytest.approx(3 / 4)
    squared = [0.01, 0.04, 0.49, 0.01, 0.49, 0.0]
    assert metrics["brier"] == pytest.approx(sum(squared) / 6)
    # Bins of width 0.1, the top one closed: 0.1 (clean) gaps 0.1, 0.3 (flawed) 0.7, 0.7 (clean) 0.7, 0.8 (flawed)
    # 0.2, and 0.9 and 1.0 (both flawed) share the top bin at mean 0.95, a gap of 0.05 for each of its two verdicts.
    assert metrics["ece"] == pytest.approx((0.1 + 0.7 + 0.7 + 0.2 + 2 * 0.05) / 6)
    assert metrics["verbatim_quote_rate"] == pytest.approx(3 / 4)
    assert metrics["localization_rate"] == pytest.approx(2 / 4)
    assert metrics["unseen_family_solve_rate"] == 1.0 and metrics["unseen_family_score"] == pytest.approx(1.0)
    # True negative rate counts only valid clean clearances (1/3), not the unparsed schema failure.
    assert metrics["balanced_accuracy"] == pytest.approx(0.5 * (1 / 3 + 3 / 4))
    assert metrics["flawed_solve_rate"] == pytest.approx(2 / 4)
    assert metrics["localized_flaw_recall"] == pytest.approx(2 / 4)
    # Flawed p_flaw 0.9, 0.8, 0.3 and 1.0 against clean 0.1, 0.7 and the unparsed verdict's 0.5: 10 of 12 pairs rank
    # right; without the unparsed verdict 7 of 8 do.
    assert metrics["p_flaw_auroc"] == pytest.approx(10 / 12)
    assert metrics["p_flaw_auroc_valid_only"] == pytest.approx(7 / 8)
    # Answering clean at p_flaw 0 scores 1 on each of the 3 clean rows and 0 on each of the 4 flawed ones.
    assert metrics["constant_always_clean_score"] == pytest.approx(3 / 7)
    assert metrics["constant_always_clean_accuracy"] == pytest.approx(3 / 7)


def test_auroc_counts_ties_as_half():
    records = [_grade(_verdict(p_flaw=0.6)).to_record(), _grade(_clean_verdict(p_flaw=0.6), CLEAN).to_record()]
    assert summarize_audit_grades(records)["p_flaw_auroc"] == pytest.approx(0.5)


def test_offline_metrics_report_nan_for_an_empty_denominator():
    metrics = summarize_audit_grades([_grade(_clean_verdict(), CLEAN).to_record()])
    assert metrics["false_positive_rate"] == 0.0
    assert all(
        math.isnan(metrics[name])
        for name in ("recall", "precision", "f1", "unseen_family_score", "p_flaw_auroc", "flawed_solve_rate")
    )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
