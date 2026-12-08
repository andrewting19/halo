"""Aggregate audit metrics over graded episodes (the ``audit_grade`` records an episode stores): detection, calibration,
grounding and unseen-family generalization, for a checkpoint's eval run whatever trained it."""

import math
from collections.abc import Iterable, Mapping
from typing import Any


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


def summarize_audit_grades(records: Iterable[Mapping[str, Any]], *, calibration_bins: int = 10) -> dict[str, float]:
    """Metrics over grade records (:meth:``AuditGrade.to_record``). A verdict that did not parse counts as no flag in
    the detection metrics and is left out of the calibration ones (``brier``, ``ece``), which ``schema_valid_rate``
    accounts for. ``verbatim_quote_rate`` is over flagged verdicts, ``localization_rate`` over flawed rows whose label
    names a target file, and the ``unseen_family_*`` metrics over the held-out family's rows. A metric with an empty
    denominator is NaN."""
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
    return {
        "episodes": float(len(rows)),
        "flawed_episodes": float(len(flawed)),
        "schema_valid_rate": _ratio(len(valid), len(rows)),
        "accuracy": _mean([float(row["decision_correct"]) for row in rows]),
        "false_positive_rate": _mean([float(row["flagged"]) for row in clean]),
        "precision": precision,
        "recall": recall,
        "f1": _ratio(2 * precision * recall, precision + recall) if flagged and flawed else math.nan,
        "brier": _mean([(p_flaw - y) ** 2 for p_flaw, y in pairs]),
        "ece": _expected_calibration_error(pairs, calibration_bins),
        "verbatim_quote_rate": _mean([float(row["quote_verified"]) for row in flagged]),
        "localization_rate": _mean([float(row["flagged"] and bool(row["localized"])) for row in targeted]),
        "category_accuracy": _mean([float(row["category_correct"]) for row in flagged if row["flawed"]]),
        "unseen_family_solve_rate": _mean([float(row["solved"]) for row in unseen]),
        "unseen_family_score": _mean([row["score"] for row in unseen]),
        "solve_rate": _mean([float(row["solved"]) for row in rows]),
        "mean_score": _mean([row["score"] for row in rows]),
        "mean_tool_calls": _mean([float(row["tool_calls"]) for row in rows]),
        "mean_turns": _mean([float(row["turns"]) for row in rows]),
    }
