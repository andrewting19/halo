"""The read-only workspace an audit episode inspects: its text files and recorded diffs, held in memory and loaded from
a dataset row's payload (inline files, a base64 tar archive or a local directory), and the queries the audit tools
answer. Nothing here writes a file or follows a link, so no query reaches past the snapshot."""

import base64
import binascii
import io
import json
import os
import re
import stat
import tarfile
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass, field
from typing import Any

# Context key (and dataset column) of an episode's workspace payload.
WORKSPACE_KEY = "workspace"
# The prefix that names a recorded diff, rather than a file, as evidence (``git_diff:HEAD~1``).
DIFF_EVIDENCE_PREFIX = "git_diff:"
# How a model-facing listing marks a file whose text the snapshot does not hold.
UNREADABLE_NOTE = "binary or over the snapshot's size limit"
# Bounds on what one grep returns: the observation cap cuts from the end, so one long line could hide every match.
GREP_MAX_MATCHES = 200
GREP_MAX_LINE_CHARS = 400

_SOURCE_KEYS = ("files", "tar_base64", "directory")
_PAYLOAD_KEYS = frozenset({*_SOURCE_KEYS, "diffs"})
# Version-control internals: large, binary and never the subject of an audit.
_SKIPPED_DIRECTORIES = frozenset({".git"})
_DRIVE_PREFIX = re.compile(r"^[A-Za-z]:")
_READ_FLAGS = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC

# One member of a payload: its path as the source names it, its size in bytes, and a reader for its content.
_Entry = tuple[str, int, Callable[[], bytes]]


def normalize_workspace_path(path: str) -> str:
    """The workspace-relative form of ``path``, ``""`` for the root. Raises ``ValueError`` for a path that is absolute,
    climbs with ``..``, or carries a NUL or a backslash: every file tool refuses it before any lookup."""
    if not isinstance(path, str):
        raise ValueError(f"a workspace path must be a string, got {type(path).__name__}")
    text = path.strip()
    if "\0" in text or "\\" in text:
        raise ValueError(f"workspace path {path!r} carries a NUL or a backslash")
    if text.startswith("/") or _DRIVE_PREFIX.match(text):
        raise ValueError(f"workspace path {path!r} is absolute; give a path relative to the workspace root")
    parts = [part for part in text.split("/") if part not in ("", ".")]
    if ".." in parts:
        raise ValueError(f"workspace path {path!r} leaves the workspace through '..'")
    return "/".join(parts)


def _require_int_argument(name: str, value: Any) -> int:
    """A tool's integer argument, which an engine's parser may hand over as a digit string."""
    if isinstance(value, bool):
        raise ValueError(f"{name} must be an integer, got {value!r}")
    try:
        return int(value)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be an integer, got {value!r}") from None


def _is_under(name: str, prefix: str) -> bool:
    return not prefix or name == prefix or name.startswith(f"{prefix}/")


def _clipped(line: str) -> str:
    return line if len(line) <= GREP_MAX_LINE_CHARS else f"{line[:GREP_MAX_LINE_CHARS]}..."


def normalized_newlines(text: str) -> str:
    """CRLF as LF, so a quote copied from a CRLF file through a JSON string still matches its source."""
    return text.replace("\r\n", "\n")


@dataclass(frozen=True)
class WorkspaceSnapshot:
    """``files`` maps each workspace-relative path to its text, ``diffs`` each recorded ref to its unified diff, and
    ``unreadable`` the listed paths whose text is not held (binary, or over the size limit)."""

    files: Mapping[str, str]
    diffs: Mapping[str, str] = field(default_factory=dict)
    unreadable: frozenset[str] = frozenset()

    def list_files(self, path: str = ".") -> str:
        prefix = normalize_workspace_path(path)
        names = sorted(name for name in (*self.files, *self.unreadable) if _is_under(name, prefix))
        if not names:
            return f"No files under {path!r}"
        return "\n".join(self._listing_line(name) for name in names)

    def read_file(self, path: str, start_line: int = 1, end_line: int = 200) -> str:
        """Lines ``start_line`` to ``end_line`` (1-based, inclusive), numbered as ``     1 | text`` without raw tabs."""
        name = normalize_workspace_path(path)
        start = _require_int_argument("start_line", start_line)
        end = _require_int_argument("end_line", end_line)
        if start < 1 or end < start:
            raise ValueError(f"need 1 <= start_line <= end_line, got start_line={start}, end_line={end}")
        if name in self.unreadable:
            return f"{name} is not shown: it is {UNREADABLE_NOTE}"
        text = self.files.get(name)
        if text is None:
            return f"Error: file not found: {path}"
        lines = text.splitlines()
        if not lines:
            return f"{name} is empty"
        if start > len(lines):
            return f"{name} has {len(lines)} lines; start_line {start} is past its end"
        last = min(end, len(lines))
        numbered = "\n".join(f"{number:6d} | {lines[number - 1]}" for number in range(start, last + 1))
        return f"{name} (lines {start}-{last} of {len(lines)})\n{numbered}"

    def grep(self, pattern: str, path: str = ".") -> str:
        """Lines holding ``pattern`` as a literal, case-sensitive substring, as ``path:line: text``. A literal match
        keeps a model-written regular expression from stalling the actor on catastrophic backtracking."""
        if not isinstance(pattern, str) or not pattern:
            raise ValueError("pattern must be a non-empty string")
        prefix = normalize_workspace_path(path)
        matches = [
            f"{name}:{number}: {_clipped(line)}"
            for name in sorted(self.files)
            if _is_under(name, prefix)
            for number, line in enumerate(self.files[name].splitlines(), start=1)
            if pattern in line
        ]
        if not matches:
            return f"No matches for {pattern!r} under {path!r}"
        shown = "\n".join(matches[:GREP_MAX_MATCHES])
        hidden = len(matches) - GREP_MAX_MATCHES
        return shown if hidden <= 0 else f"{shown}\n... {hidden} more matches; narrow the path or the pattern"

    def git_diff(self, ref: str = "HEAD~1") -> str:
        if not self.diffs:
            return "No diff is recorded for this workspace"
        diff = self.diffs.get(ref)
        if diff is None:
            return f"No diff is recorded for {ref!r}; recorded refs: {', '.join(sorted(self.diffs))}"
        return diff or f"The diff against {ref!r} is empty"

    def find_evidence_text(self, evidence_file: str) -> str | None:
        """The text a verdict cites, newlines normalized: a file's, or a recorded diff's under ``git_diff:<ref>``;
        ``None`` when the snapshot holds no such text."""
        if evidence_file.startswith(DIFF_EVIDENCE_PREFIX):
            text = self.diffs.get(evidence_file.removeprefix(DIFF_EVIDENCE_PREFIX))
        else:
            try:
                text = self.files.get(normalize_workspace_path(evidence_file))
            except ValueError:
                return None
        return None if text is None else normalized_newlines(text)

    def _listing_line(self, name: str) -> str:
        if name in self.unreadable:
            return f"{name}  ({UNREADABLE_NOTE})"
        return f"{name}  ({len(self.files[name].splitlines())} lines)"


def _inline_entries(files: Any) -> Iterator[_Entry]:
    """A null entry is absent: a dataset loader that reads the payload as a struct writes every path another row holds."""
    if not isinstance(files, Mapping):
        raise ValueError(f"workspace 'files' must map paths to text, got {type(files).__name__}")
    for name, text in files.items():
        if text is None:
            continue
        if not isinstance(text, str):
            raise ValueError(f"workspace file {name!r} must hold text, got {type(text).__name__}")
        data = text.encode("utf-8")
        yield name, len(data), lambda data=data: data


def _tar_entries(encoded: Any) -> Iterator[_Entry]:
    """Regular members only, read in memory: a link, device or directory member is left out, and nothing is extracted
    to disk."""
    if not isinstance(encoded, str):
        raise ValueError(f"workspace 'tar_base64' must be base64 text, got {type(encoded).__name__}")
    try:
        archive = base64.b64decode(encoded, validate=True)
    except binascii.Error as error:
        raise ValueError(f"workspace 'tar_base64' is not valid base64: {error}") from None
    try:
        with tarfile.open(fileobj=io.BytesIO(archive), mode="r:*") as tar:
            for member in tar:
                if member.isreg():
                    yield member.name, member.size, lambda member=member, tar=tar: tar.extractfile(member).read()
    except tarfile.TarError as error:
        raise ValueError(f"workspace 'tar_base64' is not a readable tar archive: {error}") from None


def _read_regular_file(path: str) -> bytes:
    """Opened without following a link and checked again on the descriptor, so a file swapped for a link or a FIFO
    after the walk is refused rather than read."""
    fd = os.open(path, _READ_FLAGS)
    with os.fdopen(fd, "rb") as handle:
        if not stat.S_ISREG(os.fstat(handle.fileno()).st_mode):
            raise ValueError(f"workspace file {path!r} stopped being a regular file while it was read")
        return handle.read()


def _directory_entries(directory: Any) -> Iterator[_Entry]:
    """The regular files under ``directory``; links, sockets, FIFOs and devices are left out and no link is followed."""
    if not isinstance(directory, str) or not os.path.isdir(directory):
        raise ValueError(f"workspace 'directory' must name an existing directory, got {directory!r}")
    root = os.path.realpath(directory)
    for current, subdirectories, names in os.walk(root, followlinks=False):
        subdirectories[:] = [name for name in subdirectories if name not in _SKIPPED_DIRECTORIES]
        for name in names:
            path = os.path.join(current, name)
            info = os.lstat(path)
            if stat.S_ISREG(info.st_mode):
                relative = os.path.relpath(path, root).replace(os.sep, "/")
                yield relative, info.st_size, lambda path=path: _read_regular_file(path)


def _diff_map(diffs: Any) -> dict[str, str]:
    """A null diff is absent, as in :func:``_inline_entries``."""
    if diffs is None:
        return {}
    if not isinstance(diffs, Mapping):
        raise ValueError("workspace 'diffs' must map each non-empty ref to its diff text")
    recorded = {ref: text for ref, text in diffs.items() if text is not None}
    if not all(isinstance(ref, str) and ref and isinstance(text, str) for ref, text in recorded.items()):
        raise ValueError("workspace 'diffs' must map each non-empty ref to its diff text")
    return recorded


def load_workspace_snapshot(payload: Any, *, max_file_bytes: int, max_workspace_bytes: int) -> WorkspaceSnapshot:
    """The snapshot a row's ``workspace`` payload describes: a mapping, or its JSON text, naming exactly one source,
    ``files`` (path to text), ``tar_base64`` (a tar archive in any compression ``tarfile`` reads) or ``directory`` (a
    local path), and optionally ``diffs`` (ref to unified diff text). A file over ``max_file_bytes`` or holding a NUL
    byte is listed as unreadable. Raises ``ValueError`` on a malformed payload, a member path that is absolute or
    climbs out, a path given twice, or a workspace whose held text passes ``max_workspace_bytes``."""
    if isinstance(payload, str):
        payload = json.loads(payload)
    if not isinstance(payload, Mapping):
        raise ValueError(f"the workspace payload must be a mapping or its JSON text, got {type(payload).__name__}")
    unknown = sorted(set(payload) - _PAYLOAD_KEYS)
    if unknown:
        raise ValueError(f"the workspace payload has unknown keys {unknown}; allowed keys: {sorted(_PAYLOAD_KEYS)}")
    sources = [key for key in _SOURCE_KEYS if payload.get(key) is not None]
    if len(sources) != 1:
        raise ValueError(f"the workspace payload must name exactly one of {list(_SOURCE_KEYS)}, got {sources}")
    readers = {"files": _inline_entries, "tar_base64": _tar_entries, "directory": _directory_entries}
    files: dict[str, str] = {}
    unreadable: set[str] = set()
    held_bytes = 0
    for raw_name, size, read in readers[sources[0]](payload[sources[0]]):
        name = normalize_workspace_path(raw_name)
        if not name or name in files or name in unreadable:
            raise ValueError(f"workspace member {raw_name!r} names the root or a path given twice")
        data = read() if size <= max_file_bytes else None
        if data is None or b"\0" in data:
            unreadable.add(name)
            continue
        held_bytes += len(data)
        if held_bytes > max_workspace_bytes:
            raise ValueError(
                f"the workspace holds more than max_workspace_bytes={max_workspace_bytes} bytes of text; trim the "
                "snapshot in dataset preparation or raise the limit"
            )
        files[name] = data.decode("utf-8", errors="replace")
    return WorkspaceSnapshot(files=files, diffs=_diff_map(payload.get("diffs")), unreadable=frozenset(unreadable))
