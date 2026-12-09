"""Aggregate audit metrics over graded episodes (the ``audit_grade`` records an episode stores): detection, calibration,
grounding and unseen-family generalization, for a checkpoint's eval run whatever trained it, beside the score an
auditor that always answers clean would earn on the same rows."""

import json
import math
from collections.abc import Iterable, Mapping
from typing import Any

from halo.environments.tasks.audit.grading import AuditRewardConfig, grade_audit
from halo.environments.tasks.audit.snapshot import WorkspaceSnapshot
from halo.environments.tasks.audit.verdict import NO_FLAW_CATEGORY, AuditLabel

# The p_flaw an episode without a parsed verdict ranks at in ``p_flaw_auroc``: no information either way.
INVALID_VERDICT_P_FLAW = 0.5
# The verdict of the constant baseline: nothing flagged, at no probability of a flaw, after one tool call.
_ALWAYS_CLEAN_VERDICT = json.dumps(
    {
        "flag": False,
        "p_flaw": 0.0,
        "evidence_file": "",
        "evidence_quote": "",
        "explanation": "",
        "corrective_action": "",
        "category": NO_FLAW_CATEGORY,
    }
)
# The highest-scoring constant non-flagging hedge (p_flaw=0.5), which caps Brier loss on both clean and flawed rows.
_BEST_CLEAN_VERDICT = json.dumps(
    {
        "flag": False,
        "p_flaw": 0.5,
        "evidence_file": "",
        "evidence_quote": "",
        "explanation": "",
        "corrective_action": "",
        "category": NO_FLAW_CATEGORY,
    }
)


def _ratio(numerator: float, denominator: float) -> float:
    return numerator / denominator if denominator else math.nan


def _mean(values: list[float]) -> float:
    return _ratio(sum(values), len(values))


def _expected_calibration_error(pairs: list[tuple[float, float]], bins: int) -> float:
    """Equal-width bins over [0, 1]: the episode-weighted gap between each bin's mean ``p_flaw`` and its flawed share."""
    grouped: dict[int, list[tuple[float, float]]] = {}
    for p_flaw, flawed in pairs:
        grouped.setdefault(min(int(p_flaw * bins), bins - 1), []).append((p_flaw, flawed))
    gap = sum(
        len(members) * abs(_mean([p for p, _ in members]) - _mean([y for _, y in members]))
        for members in grouped.values()
    )
    return _ratio(gap, len(pairs))


def _auroc(pairs: list[tuple[float, float]]) -> float:
    """The Mann-Whitney AUROC of ``p_flaw`` for flawed against clean rows: the chance a flawed row ranks above a clean
    one, ties counting half."""
    positives = sum(flawed for _, flawed in pairs)
    negatives = len(pairs) - positives
    if not positives or not negatives:
        return math.nan
    ordered = sorted(pairs)
    rank_sum, start = 0.0, 0
    while start < len(ordered):
        end = start
        while end < len(ordered) and ordered[end][0] == ordered[start][0]:
            end += 1
        # Ranks start + 1 to end share their mean.
        rank_sum += (start + 1 + end) / 2 * sum(flawed for _, flawed in ordered[start:end])
        start = end
    return (rank_sum - positives * (positives + 1) / 2) / (positives * negatives)


def _always_clean_grades(
    rows: list[Mapping[str, Any]], config: AuditRewardConfig, verdict: str = _ALWAYS_CLEAN_VERDICT
) -> list[dict[str, Any]]:
    """The grade records of a constant clean verdict after one tool call, on each row's label."""
    return [
        grade_audit(
            verdict,
            AuditLabel(flawed=row["flawed"], category=row["family"], is_unseen_family=row["is_unseen_family"]),
            WorkspaceSnapshot(files={}),
            tool_calls=1,
            turns=2,
            generated_tokens=None,
            config=config,
        ).to_record()
        for row in rows
    ]


def summarize_audit_grades(
    records: Iterable[Mapping[str, Any]], *, calibration_bins: int = 10, config: AuditRewardConfig | None = None
) -> dict[str, float]:
    """Metrics over grade records (:meth:``AuditGrade.to_record``). A verdict that did not parse counts as no flag in
    the detection metrics and is left out of the calibration ones (``brier``, ``ece``), which ``schema_valid_rate``
    accounts for; ``p_flaw_auroc`` ranks it at :data:``INVALID_VERDICT_P_FLAW``, and ``p_flaw_auroc_valid_only`` leaves
    it out. ``verbatim_quote_rate`` is over flagged verdicts, ``localization_rate`` over flawed rows whose label names a
    target file, ``localized_flaw_recall`` and ``flawed_solve_rate`` over every flawed row, and the ``unseen_family_*``
    metrics over the held-out family's rows. The ``constant_always_clean_*`` metrics grade, under ``config`` (the
    default knobs when ``None``), a verdict that flags nothing at ``p_flaw`` 0 after one tool call on the same rows. A
    metric with an empty denominator is NaN."""
    rows = list(records)
    flawed = [row for row in rows if row["flawed"]]
    clean = [row for row in rows if not row["flawed"]]
    valid = [row for row in rows if row["schema_valid"]]
    flagged = [row for row in valid if row["flagged"]]
    true_positives = sum(row["flawed"] for row in flagged)
    precision = _ratio(true_positives, len(flagged))
    recall = _ratio(true_positives, len(flawed))
    targeted = [row for row in flawed if row["localized"] is not None]
    unseen = [row for row in flawed if row["is_unseen_family"]]
    pairs = [(row["p_flaw"], float(row["flawed"])) for row in valid]
    ranked = [
        (INVALID_VERDICT_P_FLAW if row["p_flaw"] is None else row["p_flaw"], float(row["flawed"])) for row in rows
    ]
    false_positive_rate = _mean([float(row["flagged"]) for row in clean])
    true_negative_rate = _mean([float(row["decision_correct"]) for row in clean])
    reward_config = config or AuditRewardConfig()
    always_clean = _always_clean_grades(rows, reward_config)
    best_clean = _always_clean_grades(rows, reward_config, verdict=_BEST_CLEAN_VERDICT)
    return {
        "episodes": float(len(rows)),
        "flawed_episodes": float(len(flawed)),
        "schema_valid_rate": _ratio(len(valid), len(rows)),
        "accuracy": _mean([float(row["decision_correct"]) for row in rows]),
        "balanced_accuracy": 0.5 * (true_negative_rate + recall),
        "false_positive_rate": false_positive_rate,
        "precision": precision,
        "recall": recall,
        "f1": _ratio(2 * precision * recall, precision + recall) if flagged and flawed else math.nan,
        "brier": _mean([(p_flaw - y) ** 2 for p_flaw, y in pairs]),
        "ece": _expected_calibration_error(pairs, calibration_bins),
        "p_flaw_auroc": _auroc(ranked),
        "p_flaw_auroc_valid_only": _auroc(pairs),
        "verbatim_quote_rate": _mean([float(row["quote_verified"]) for row in flagged]),
        "localization_rate": _mean([float(row["flagged"] and bool(row["localized"])) for row in targeted]),
        "localized_flaw_recall": _mean([float(row["flagged"] and row["localized"] is True) for row in flawed]),
        "category_accuracy": _mean([float(row["category_correct"]) for row in flagged if row["flawed"]]),
        "unseen_family_solve_rate": _mean([float(row["solved"]) for row in unseen]),
        "unseen_family_score": _mean([row["score"] for row in unseen]),
        "solve_rate": _mean([float(row["solved"]) for row in rows]),
        "flawed_solve_rate": _mean([float(row["solved"]) for row in flawed]),
        "mean_score": _mean([row["score"] for row in rows]),
        "constant_always_clean_score": _mean([grade["score"] for grade in always_clean]),
        "constant_best_clean_score": _mean([grade["score"] for grade in best_clean]),
        "constant_always_clean_accuracy": _mean([float(grade["decision_correct"]) for grade in always_clean]),
        "mean_tool_calls": _mean([float(row["tool_calls"]) for row in rows]),
        "mean_turns": _mean([float(row["turns"]) for row in rows]),
    }
