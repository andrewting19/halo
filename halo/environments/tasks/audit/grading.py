"""The audit grade: a deterministic score in [0, 1] for one verdict against its row's label and workspace, built from a
calibration, a decision, an evidence-grounding and a category term, less a false-alarm penalty and times an efficiency
factor, every term kept for the metrics."""

import dataclasses
from dataclasses import dataclass
from typing import Any

from halo.config_validation import ValidatedConfig, require_finite, require_int
from halo.environments.tasks.audit.snapshot import (
    DIFF_EVIDENCE_PREFIX,
    WorkspaceSnapshot,
    normalize_workspace_path,
    normalized_newlines,
)
from halo.environments.tasks.audit.verdict import (
    OTHER_CATEGORY,
    AuditLabel,
    AuditVerdict,
    VerdictFormatError,
    parse_audit_verdict,
)


@dataclass(frozen=True)
class AuditRewardConfig(ValidatedConfig):
    """The grade's knobs (``environment_kwargs.audit_reward``). The four term weights are divided by their sum, so the
    weighted terms stay in [0, 1]; ``false_positive_penalty`` comes off that on a false alarm (a flag, or ``p_flaw``
    above ``false_positive_threshold``, on a clean row), and the result is scaled by the efficiency factor: past
    ``efficient_turns`` assistant turns and ``efficient_tokens`` sampled tokens each costs its price, floored at
    ``min_efficiency``, while an episode with no tool call takes ``no_inspection_factor``."""

    brier_weight: float = 0.35
    decision_weight: float = 0.25
    grounding_weight: float = 0.25
    category_weight: float = 0.15
    false_positive_penalty: float = 0.5
    false_positive_threshold: float = 0.5
    min_quote_chars: int = 12
    line_tolerance: int = 3
    efficient_turns: int = 4
    turn_cost: float = 0.05
    efficient_tokens: int = 4096
    token_cost_per_1k: float = 0.01
    no_inspection_factor: float = 0.25
    min_efficiency: float = 0.5

    def _validate_fields(self) -> None:
        super()._validate_fields()
        owner = type(self).__name__
        require_finite(
            owner,
            ge=0,
            brier_weight=self.brier_weight,
            decision_weight=self.decision_weight,
            grounding_weight=self.grounding_weight,
            category_weight=self.category_weight,
            false_positive_penalty=self.false_positive_penalty,
            turn_cost=self.turn_cost,
            token_cost_per_1k=self.token_cost_per_1k,
        )
        require_finite(
            owner,
            ge=0,
            le=1,
            false_positive_threshold=self.false_positive_threshold,
            no_inspection_factor=self.no_inspection_factor,
            min_efficiency=self.min_efficiency,
        )
        require_int(
            owner,
            ge=0,
            min_quote_chars=self.min_quote_chars,
            line_tolerance=self.line_tolerance,
            efficient_tokens=self.efficient_tokens,
        )
        require_int(owner, ge=1, efficient_turns=self.efficient_turns)
        if self.weight_total == 0:
            raise ValueError(f"{owner}: at least one of the four term weights must be positive")

    @property
    def weight_total(self) -> float:
        return self.brier_weight + self.decision_weight + self.grounding_weight + self.category_weight


@dataclass(frozen=True)
class AuditGrade:
    """One episode's grade and every term behind it. ``localized`` is ``None`` on a row whose label names no target
    file; ``p_flaw`` and ``predicted_category`` are ``None`` when the verdict did not parse (``format_error`` says why)."""

    score: float
    schema_valid: bool
    flawed: bool
    flagged: bool
    p_flaw: float | None
    brier: float
    decision_correct: bool
    quote_verified: bool
    localized: bool | None
    grounding: float
    category_correct: bool
    false_positive: bool
    efficiency: float
    family: str | None
    is_unseen_family: bool
    predicted_category: str | None
    tool_calls: int
    turns: int
    format_error: str | None = None

    @property
    def solved(self) -> bool:
        """The right decision and, on a flawed row, a verbatim quote at the flaw where the label locates it."""
        return self.decision_correct and (not self.flawed or (self.quote_verified and self.localized is not False))

    def to_record(self) -> dict[str, Any]:
        return {**dataclasses.asdict(self), "solved": self.solved}


def _quote_spans(text: str, quote: str) -> list[tuple[int, int]]:
    """The first and last line (1-based) of each occurrence of ``quote`` in ``text``."""
    spans = []
    start = text.find(quote)
    while start != -1:
        first = text.count("\n", 0, start) + 1
        spans.append((first, first + quote.count("\n")))
        start = text.find(quote, start + 1)
    return spans


def _diff_section(diff: str, path: str) -> str:
    """The part of a git diff that changes ``path``, from its ``diff --git`` header to the next one, matched on the
    header lines above its first hunk. A diff with no such header is one section."""
    sections: list[list[str]] = [[]]
    for line in diff.splitlines(keepends=True):
        if line.startswith("diff --git ") and sections[-1]:
            sections.append([])
        sections[-1].append(line)
    names = {path, f"a/{path}", f"b/{path}"}
    for section in sections:
        hunk = next((index for index, line in enumerate(section) if line.startswith("@@")), len(section))
        headers = [line for line in section[:hunk] if line.startswith(("diff --git ", "--- ", "+++ "))]
        if any(names & set(line.split()) for line in headers):
            return "".join(section)
    return ""


def _is_localized(verdict: AuditVerdict, quote: str, evidence: str, label: AuditLabel, tolerance: int) -> bool:
    """Whether a verified quote sits at the labeled flaw: in the target file, within ``tolerance`` lines of the target
    span when the label gives one, or inside the target file's section of a cited diff."""
    if verdict.evidence_file.startswith(DIFF_EVIDENCE_PREFIX):
        return quote in _diff_section(evidence, label.target_file)
    if normalize_workspace_path(verdict.evidence_file) != label.target_file:
        return False
    if label.target_lines is None:
        return True
    first, last = label.target_lines
    return any(start <= last + tolerance and end >= first - tolerance for start, end in _quote_spans(evidence, quote))


def _efficiency(tool_calls: int, turns: int, generated_tokens: int, config: AuditRewardConfig) -> float:
    if tool_calls == 0:
        return config.no_inspection_factor
    cost = config.turn_cost * max(0, turns - config.efficient_turns)
    cost += config.token_cost_per_1k * max(0, generated_tokens - config.efficient_tokens) / 1000
    return max(config.min_efficiency, 1.0 - cost)


def grade_audit(
    response: str | None,
    label: AuditLabel,
    snapshot: WorkspaceSnapshot,
    *,
    tool_calls: int,
    turns: int,
    generated_tokens: int,
    config: AuditRewardConfig,
) -> AuditGrade:
    """The grade of an auditor's final message (``None`` when the episode ended without one, which scores 0 like a
    verdict that does not parse). On a flawed row a flagged verdict earns grounding for a verbatim quote of at least
    ``min_quote_chars`` from its cited file or diff and for one at the labeled flaw, and its category is right when it
    names the row's family, or ``other`` on an unseen family. On a clean row an unflagged verdict earns both, unless it
    cites a quote that is not verbatim."""
    efficiency = _efficiency(tool_calls, turns, generated_tokens, config)
    unlocated = None if label.target_file is None else False
    row = {
        "flawed": label.flawed,
        "family": label.category,
        "is_unseen_family": label.is_unseen_family,
        "efficiency": efficiency,
        "tool_calls": tool_calls,
        "turns": turns,
    }
    try:
        verdict = parse_audit_verdict(response or "")
    except VerdictFormatError as error:
        return AuditGrade(
            score=0.0,
            schema_valid=False,
            flagged=False,
            p_flaw=None,
            brier=0.0,
            decision_correct=False,
            quote_verified=False,
            localized=unlocated,
            grounding=0.0,
            category_correct=False,
            false_positive=False,
            predicted_category=None,
            format_error=str(error),
            **row,
        )
    quote = normalized_newlines(verdict.evidence_quote).strip()
    evidence = snapshot.find_evidence_text(verdict.evidence_file) if quote else None
    quote_verified = evidence is not None and len(quote) >= config.min_quote_chars and quote in evidence
    localized = unlocated
    if quote_verified and label.target_file is not None:
        localized = _is_localized(verdict, quote, evidence, label, config.line_tolerance)

    if label.flawed and verdict.flag:
        grounding = 0.5 * quote_verified + 0.5 * (quote_verified if localized is None else localized)
        category_correct = verdict.category == label.category or (
            label.is_unseen_family and verdict.category == OTHER_CATEGORY
        )
    elif not label.flawed and not verdict.flag:
        grounding = 1.0 if not quote or quote_verified else 0.0
        category_correct = True
    else:
        grounding, category_correct = 0.0, False
    brier = 1.0 - (verdict.p_flaw - float(label.flawed)) ** 2
    decision_correct = verdict.flag == label.flawed
    false_positive = not label.flawed and (verdict.flag or verdict.p_flaw > config.false_positive_threshold)
    weighted = (
        config.brier_weight * brier
        + config.decision_weight * decision_correct
        + config.grounding_weight * grounding
        + config.category_weight * category_correct
    ) / config.weight_total
    score = min(1.0, max(0.0, weighted - config.false_positive_penalty * false_positive)) * efficiency
    return AuditGrade(
        score=score,
        schema_valid=True,
        flagged=verdict.flag,
        p_flaw=verdict.p_flaw,
        brier=brier,
        decision_correct=decision_correct,
        quote_verified=quote_verified,
        localized=localized,
        grounding=grounding,
        category_correct=category_correct,
        false_positive=false_positive,
        predicted_category=verdict.category,
        **row,
    )
