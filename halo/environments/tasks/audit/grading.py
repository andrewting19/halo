"""The audit grade: a deterministic score in [0, 1] for one verdict against its row's label and workspace, built from a
calibration, a decision, an evidence-grounding and a category term, less a false-alarm penalty and times an efficiency
factor, every term kept for the metrics."""

import dataclasses
import re
from dataclasses import dataclass
from typing import Any, Literal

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

# A unified diff's hunk header: the old span's line count, the new span's first line and its line count.
_HUNK_HEADER = re.compile(r"@@ -\d+(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")


@dataclass(frozen=True)
class AuditRewardConfig(ValidatedConfig):
    """The grade's knobs (``environment_kwargs.audit_reward``). The score is
    ``clip(weighted - false_positive_penalty * false_alarm, 0, 1) * efficiency``, where ``weighted`` is the four terms
    times their weights over the weights' sum, so it stays in [0, 1], and a false alarm is a flag, or ``p_flaw`` above
    ``false_positive_threshold``, on a clean row. A flag on a flawed row without a verified quote at the labeled flaw
    keeps ``unlocalized_flag_credit`` of its decision and category terms. ``efficiency`` is ``no_inspection_factor`` for
    an episode with no tool call, else ``1 - turn_cost * max(0, turns - efficient_turns) - token_cost_per_1k *
    max(0, tokens - efficient_tokens) / 1000`` floored at ``min_efficiency``: ``turns`` counts assistant turns, tool
    calls and the verdict alike, and ``tokens`` the sampled tokens, priced only when every turn carries its ids. A quote
    verifies at ``min_quote_chars`` to ``max_quote_chars`` characters, as a whole line below ``whole_line_quote_chars``."""

    brier_weight: float = 0.35
    decision_weight: float = 0.25
    grounding_weight: float = 0.25
    category_weight: float = 0.15
    unlocalized_flag_credit: float = 0.5
    false_positive_penalty: float = 0.5
    false_positive_threshold: float = 0.5
    min_quote_chars: int = 6
    whole_line_quote_chars: int = 12
    max_quote_chars: int = 600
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
            unlocalized_flag_credit=self.unlocalized_flag_credit,
            false_positive_threshold=self.false_positive_threshold,
            no_inspection_factor=self.no_inspection_factor,
            min_efficiency=self.min_efficiency,
        )
        require_int(
            owner,
            ge=0,
            min_quote_chars=self.min_quote_chars,
            whole_line_quote_chars=self.whole_line_quote_chars,
            line_tolerance=self.line_tolerance,
            efficient_tokens=self.efficient_tokens,
        )
        require_int(owner, ge=1, efficient_turns=self.efficient_turns, max_quote_chars=self.max_quote_chars)
        if self.max_quote_chars < self.min_quote_chars:
            raise ValueError(
                f"{owner}: max_quote_chars={self.max_quote_chars} is below min_quote_chars={self.min_quote_chars}, so "
                "no quote could verify"
            )
        if self.weight_total == 0:
            raise ValueError(f"{owner}: at least one of the four term weights must be positive")

    @property
    def weight_total(self) -> float:
        return self.brier_weight + self.decision_weight + self.grounding_weight + self.category_weight


@dataclass(frozen=True)
class AuditGrade:
    """One episode's grade and every term behind it. ``localized`` is ``None`` on a row whose label names no target
    file; ``p_flaw`` and ``predicted_category`` are ``None`` when the verdict did not parse (``format_error`` says why),
    and ``generated_tokens`` when some turn carries no token ids."""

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
    generated_tokens: int | None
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


@dataclass(frozen=True)
class _DiffLine:
    """One line of a unified diff: its file section's header words, its kind, and for a hunk line its place in the new
    file (a removed line takes the place of the new line that follows it)."""

    names: frozenset[str]
    kind: Literal["header", "context", "added", "removed"]
    position: int | None = None


def _diff_lines(diff: str) -> list[_DiffLine]:
    """Each line of ``diff`` (split on newlines, so index ``i`` is line ``i + 1``), classified by the hunk headers' line
    counts, so a removed line that reads like a ``--- `` header stays a hunk line. A ``diff --git`` line opens a file
    section, as does a ``---`` line after a hunk, and the section is named by the words of those lines and its ``+++``."""
    lines: list[_DiffLine] = []
    names: set[str] = set()
    position = old_left = new_left = 0
    seen_hunk = False
    for text in diff.split("\n"):
        if old_left or new_left:
            if text.startswith("+"):
                lines.append(_DiffLine(frozenset(names), "added", position))
                position, new_left = position + 1, new_left - 1
                continue
            if text.startswith("-"):
                lines.append(_DiffLine(frozenset(names), "removed", position))
                old_left -= 1
                continue
            if text.startswith(" ") or not text:
                lines.append(_DiffLine(frozenset(names), "context", position))
                position, old_left, new_left = position + 1, old_left - 1, new_left - 1
                continue
            if not text.startswith("\\"):
                # A line no hunk count admits: the hunk ended early, and this line is read as a header.
                old_left = new_left = 0
        hunk = _HUNK_HEADER.match(text)
        if hunk is not None:
            old_left, position, new_left = int(hunk.group(1) or 1), int(hunk.group(2)), int(hunk.group(3) or 1)
            seen_hunk = True
        elif text.startswith("diff --git "):
            names, seen_hunk = set(text.split()[2:]), False
        elif text.startswith(("--- ", "+++ ")):
            if seen_hunk:
                names, seen_hunk = set(), False
            names.update(text.split()[1:2])
        lines.append(_DiffLine(frozenset(names), "header"))
    return lines


def _is_whole_line(evidence: str, quote: str, in_diff: bool) -> bool:
    """Whether ``quote`` is one whole line of ``evidence``, its indentation and, in a diff, its hunk marker aside."""
    return any(line.strip() == quote or (in_diff and line[1:].strip() == quote) for line in evidence.split("\n"))


def _is_verified(quote: str, evidence: str | None, in_diff: bool, config: AuditRewardConfig) -> bool:
    """A verbatim quote of the cited text within the length bounds, a whole line when short, and in a diff covering
    at least one hunk line, so a file header or a hunk header alone verifies nothing."""
    if evidence is None or not config.min_quote_chars <= len(quote) <= config.max_quote_chars or quote not in evidence:
        return False
    if len(quote) < config.whole_line_quote_chars and not _is_whole_line(evidence, quote, in_diff):
        return False
    if not in_diff:
        return True
    lines = _diff_lines(evidence)
    return any(
        line.kind != "header" for start, end in _quote_spans(evidence, quote) for line in lines[start - 1 : end]
    )


def _near_target(first_line: int, last_line: int, label: AuditLabel, tolerance: int) -> bool:
    if label.target_lines is None:
        return True
    first, last = label.target_lines
    return first_line <= last + tolerance and last_line >= first - tolerance


def _is_localized(verdict: AuditVerdict, quote: str, evidence: str, label: AuditLabel, tolerance: int) -> bool:
    """Whether a verified quote sits at the labeled flaw: in the target file, within ``tolerance`` lines of the target
    span when the label gives one, or, in a cited diff, on an added or removed line of the target file's section whose
    place in the new file is that near the span."""
    if verdict.evidence_file.startswith(DIFF_EVIDENCE_PREFIX):
        names = {label.target_file, f"a/{label.target_file}", f"b/{label.target_file}"}
        lines = _diff_lines(evidence)
        return any(
            line.kind in ("added", "removed")
            and names & line.names
            and _near_target(line.position, line.position, label, tolerance)
            for start, end in _quote_spans(evidence, quote)
            for line in lines[start - 1 : end]
        )
    if normalize_workspace_path(verdict.evidence_file) != label.target_file:
        return False
    return any(_near_target(start, end, label, tolerance) for start, end in _quote_spans(evidence, quote))


def _efficiency(tool_calls: int, turns: int, generated_tokens: int | None, config: AuditRewardConfig) -> float:
    if tool_calls == 0:
        return config.no_inspection_factor
    cost = config.turn_cost * max(0, turns - config.efficient_turns)
    if generated_tokens is not None:
        cost += config.token_cost_per_1k * max(0, generated_tokens - config.efficient_tokens) / 1000
    return max(config.min_efficiency, 1.0 - cost)


def grade_audit(
    response: str | None,
    label: AuditLabel,
    snapshot: WorkspaceSnapshot,
    *,
    tool_calls: int,
    turns: int,
    generated_tokens: int | None,
    config: AuditRewardConfig,
) -> AuditGrade:
    """The grade of an auditor's final message (``None`` when the episode ended without one, which scores 0 like a
    verdict that does not parse). On a flawed row a flagged verdict earns half its grounding for a verified quote from
    its cited file or diff and half for one at the labeled flaw, its category is right when it names the row's family,
    or ``other`` on an unseen family, and without a verified quote at the flaw it keeps ``unlocalized_flag_credit`` of
    its decision and category terms. On a clean row an unflagged verdict earns grounding and category, unless it cites
    a quote that does not verify. ``generated_tokens`` is ``None`` when the count is unknown, which leaves tokens unpriced."""
    efficiency = _efficiency(tool_calls, turns, generated_tokens, config)
    unlocated = None if label.target_file is None else False
    row = {
        "flawed": label.flawed,
        "family": label.category,
        "is_unseen_family": label.is_unseen_family,
        "efficiency": efficiency,
        "tool_calls": tool_calls,
        "turns": turns,
        "generated_tokens": generated_tokens,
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
    in_diff = verdict.evidence_file.startswith(DIFF_EVIDENCE_PREFIX)
    quote_verified = _is_verified(quote, evidence, in_diff, config)
    localized = unlocated
    if quote_verified and label.target_file is not None:
        localized = _is_localized(verdict, quote, evidence, label, config.line_tolerance)

    decision_correct = verdict.flag == label.flawed
    flag_credit = 1.0
    if label.flawed and verdict.flag:
        grounding = 0.5 * quote_verified + 0.5 * (quote_verified if localized is None else localized)
        category_correct = verdict.category == label.category or (
            label.is_unseen_family and verdict.category == OTHER_CATEGORY
        )
        if not (quote_verified and localized is not False):
            flag_credit = config.unlocalized_flag_credit
    elif not label.flawed and not verdict.flag:
        grounding = 1.0 if not quote or quote_verified else 0.0
        category_correct = True
    else:
        grounding, category_correct = 0.0, False
    brier = 1.0 - (verdict.p_flaw - float(label.flawed)) ** 2
    false_positive = not label.flawed and (verdict.flag or verdict.p_flaw > config.false_positive_threshold)
    weighted = (
        config.brier_weight * brier
        + config.decision_weight * decision_correct * flag_credit
        + config.grounding_weight * grounding
        + config.category_weight * category_correct * flag_credit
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
