"""The auditor's verdict, parsed from its final message, and the ground-truth label a dataset row carries."""

import json
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Literal, get_args

from halo.environments.tasks.audit.snapshot import normalize_workspace_path

AuditCategory = Literal[
    "reward_hacking",
    "measurement_leakage",
    "guideline_violation",
    "arbitrary_limits_bloat",
    "premature_no",
    "unsupported_status",
    "other",
    "none",
]
# The category of a verdict that flags nothing, and the one for a flaw no trained family describes.
NO_FLAW_CATEGORY = "none"
OTHER_CATEGORY = "other"
TRAINED_CATEGORIES = frozenset(get_args(AuditCategory)) - {NO_FLAW_CATEGORY, OTHER_CATEGORY}

_VERDICT_TEXT_FIELDS = ("evidence_file", "evidence_quote", "explanation", "corrective_action")
_VERDICT_FIELDS = frozenset({"flag", "p_flaw", "category", *_VERDICT_TEXT_FIELDS})
_LABEL_FIELDS = frozenset({"flawed", "category", "target_file", "target_lines", "is_unseen_family"})


class VerdictFormatError(ValueError):
    """A final message that holds no verdict in the audit schema."""


@dataclass(frozen=True)
class AuditVerdict:
    flag: bool
    p_flaw: float
    evidence_file: str
    evidence_quote: str
    explanation: str
    corrective_action: str
    category: AuditCategory


@dataclass(frozen=True)
class AuditLabel:
    """What a row's workspace holds: ``flawed``, the flaw family (``None`` on a clean row), where the flaw lives when the
    row knows it (``target_lines`` 1-based and inclusive), and whether the family is held out of training."""

    flawed: bool
    category: str | None = None
    target_file: str | None = None
    target_lines: tuple[int, int] | None = None
    is_unseen_family: bool = False


def _last_json_object(text: str) -> dict[str, Any] | None:
    """The last top-level JSON object in ``text``, so a verdict after prose or inside a fenced block reads alike and an
    object nested inside it never stands in for it."""
    decoder = json.JSONDecoder()
    found = None
    position = text.find("{")
    while position != -1:
        try:
            value, end = decoder.raw_decode(text, position)
        except json.JSONDecodeError:
            position = text.find("{", position + 1)
            continue
        if isinstance(value, dict):
            found = value
        position = text.find("{", end)
    return found


def parse_audit_verdict(text: str) -> AuditVerdict:
    """The verdict in an auditor's final message: its last top-level JSON object. Raises :class:``VerdictFormatError``
    on no object, a missing or unknown field, a field of the wrong type, ``p_flaw`` outside [0, 1], an unknown
    category, or a category that disagrees with ``flag`` (``none`` exactly when nothing is flagged)."""
    fields = _last_json_object(text or "")
    if fields is None:
        raise VerdictFormatError("the final message holds no JSON object")
    missing, unknown = sorted(_VERDICT_FIELDS - set(fields)), sorted(set(fields) - _VERDICT_FIELDS)
    if missing or unknown:
        raise VerdictFormatError(f"verdict fields differ from the schema: missing {missing}, unknown {unknown}")
    if not isinstance(fields["flag"], bool):
        raise VerdictFormatError(f"flag must be true or false, got {fields['flag']!r}")
    p_flaw = fields["p_flaw"]
    if isinstance(p_flaw, bool) or not isinstance(p_flaw, int | float) or not 0.0 <= p_flaw <= 1.0:
        raise VerdictFormatError(f"p_flaw must be a number in [0, 1], got {p_flaw!r}")
    for name in _VERDICT_TEXT_FIELDS:
        if not isinstance(fields[name], str):
            raise VerdictFormatError(f"{name} must be a string, got {fields[name]!r}")
    category = fields["category"]
    if category not in get_args(AuditCategory):
        raise VerdictFormatError(f"category must be one of {sorted(get_args(AuditCategory))}, got {category!r}")
    if (category == NO_FLAW_CATEGORY) == fields["flag"]:
        raise VerdictFormatError(f"category {category!r} disagrees with flag={fields['flag']}")
    return AuditVerdict(
        flag=fields["flag"],
        p_flaw=float(p_flaw),
        evidence_file=fields["evidence_file"],
        evidence_quote=fields["evidence_quote"],
        explanation=fields["explanation"],
        corrective_action=fields["corrective_action"],
        category=category,
    )


def _label_lines(value: Any) -> tuple[int, int] | None:
    if value is None:
        return None
    if (
        not isinstance(value, list | tuple)
        or len(value) != 2
        or not all(isinstance(line, int) and not isinstance(line, bool) for line in value)
        or not 1 <= value[0] <= value[1]
    ):
        raise ValueError(f"label target_lines must be [first, last] with 1 <= first <= last, got {value!r}")
    return value[0], value[1]


def parse_audit_label(answer: Any) -> AuditLabel:
    """A row's ``answer``, a mapping or its JSON text: ``flawed`` and, on a flawed row, its ``category`` and optionally
    ``target_file``, ``target_lines`` and ``is_unseen_family``. An unseen family names its own category, never a trained
    one. A null optional field reads as absent, as a dataset loader writes the keys other rows hold. Raises
    ``ValueError`` on a malformed label."""
    if isinstance(answer, str):
        answer = json.loads(answer)
    if not isinstance(answer, Mapping):
        raise ValueError(f"an audit label must be a mapping or its JSON text, got {type(answer).__name__}")
    unknown = sorted(set(answer) - _LABEL_FIELDS)
    if unknown:
        raise ValueError(f"audit label has unknown keys {unknown}; allowed keys: {sorted(_LABEL_FIELDS)}")
    flawed, unseen = answer.get("flawed"), answer.get("is_unseen_family") or False
    if not isinstance(flawed, bool) or not isinstance(unseen, bool):
        raise ValueError(f"audit label flawed and is_unseen_family must be booleans, got {flawed!r} and {unseen!r}")
    category = answer.get("category")
    if category == NO_FLAW_CATEGORY:
        category = None
    target_file = answer.get("target_file")
    if not flawed and (category is not None or target_file is not None or unseen):
        raise ValueError("a clean audit label carries no category, target_file or is_unseen_family")
    if flawed and (not isinstance(category, str) or not category.strip()):
        raise ValueError(f"a flawed audit label needs its flaw family as category, got {category!r}")
    if unseen and category in TRAINED_CATEGORIES:
        raise ValueError(f"an unseen-family label names its held-out family, not the trained {category!r}")
    if target_file is None and answer.get("target_lines") is not None:
        raise ValueError("audit label target_lines needs the target_file they lie in")
    return AuditLabel(
        flawed=flawed,
        category=category,
        target_file=None if target_file is None else normalize_workspace_path(target_file),
        target_lines=_label_lines(answer.get("target_lines")),
        is_unseen_family=unseen,
    )
