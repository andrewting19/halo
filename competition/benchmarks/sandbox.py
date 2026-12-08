# SPDX-License-Identifier: MIT
# ruff: noqa: T201
"""Read Git in Docker and execute each snapshot with only the specified inputs."""

import base64
import csv
import io
import json
import os
import re
import stat
import tarfile
import uuid
from pathlib import PurePosixPath
from zipfile import ZIP_DEFLATED, ZipFile

from runner import COMMIT, LIMITS, docker

ARCHIVE_LIMIT = 32_000_000
FILE_LIMIT = 10_000_000
SAFE_PART = re.compile(r"[a-zA-Z0-9_.-]{1,100}")
ALLOWED_DOTFILES = {".gitignore"}
ENTRY_DRIVER = r"""
import base64, io, json, os, resource, subprocess, sys, time, zipfile
from pathlib import Path

root = Path("/tmp/case")
root.mkdir()
with zipfile.ZipFile(io.BytesIO(sys.stdin.buffer.read())) as z:
    z.extractall(root)
command = json.loads(sys.argv[1])
target = sys.argv[2]
start = time.perf_counter()
result = subprocess.run(command, cwd=root / "code", stdin=subprocess.DEVNULL,
                        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                        env={**os.environ, "HOME": "/tmp", "PYTHONPATH": ""}, timeout=float(sys.argv[3]))
elapsed = time.perf_counter() - start
output = root / target
data = b""
if result.returncode == 0 and target:
    if output.is_symlink() or not output.is_file() or output.stat().st_size > 10000000:
        raise SystemExit(6)
    data = output.read_bytes()
r = resource.getrusage(resource.RUSAGE_CHILDREN)
print(json.dumps({"seconds":elapsed,"cpu_seconds":r.ru_utime + r.ru_stime,"returncode":result.returncode,
                  "result":base64.b64encode(data).decode("ascii")}))
"""


def valid_path(path):
    parts = PurePosixPath(path).parts
    return bool(parts) and all(
        SAFE_PART.fullmatch(part)
        and part not in {".", ".."}
        and (not part.startswith(".") or part in ALLOWED_DOTFILES)
        for part in parts
    )


def git_in_docker(image, workspace, args, *, maximum=ARCHIVE_LIMIT):
    # Keep Git hooks and local repository configuration away from the host.
    shell = 'git -c core.hooksPath=/dev/null "$@" > /tmp/result && head -c "$LIMIT" /tmp/result'
    name = f"halo-grade-git-{uuid.uuid4().hex[:16]}"
    try:
        result = docker(
            [
                "run",
                "--rm",
                "--name",
                name,
                *LIMITS,
                "--env",
                f"LIMIT={maximum + 1}",
                "-v",
                f"{workspace}:/workspace:ro",
                image,
                "sh",
                "-c",
                shell,
                "git",
                *args,
            ],
            check=True,
            capture_output=True,
            timeout=60,
        )
        if len(result.stdout) > maximum:
            raise ValueError("Git output exceeds the pack limit")
        return result.stdout
    except BaseException:
        docker(["rm", "-f", name], capture_output=True, timeout=10)
        raise


def revisions(image, workspace):
    output = git_in_docker(
        image, workspace, ["rev-list", "--parents", "--reverse", "--topo-order", "HEAD"], maximum=2_000_000
    )
    for line in output.decode("ascii").splitlines():
        values = line.split()
        if not all(COMMIT.fullmatch(value) for value in values):
            raise ValueError("Unexpected commit hash in Git history")
        yield values[0], values[1:]


def snapshot(image, workspace, commit):
    if not COMMIT.fullmatch(commit):
        raise ValueError("Use a full Git commit hash")
    tree = git_in_docker(image, workspace, ["ls-tree", "-r", "-z", commit])
    filenames = set()
    for entry in tree.decode("utf-8").rstrip("\0").split("\0"):
        details, name = entry.split("\t", 1)
        mode, kind, _ = details.split()
        if mode not in {"100644", "100755"} or kind != "blob" or not valid_path(name):
            raise ValueError("Commit contains an unsupported path, file mode, symlink or submodule")
        filenames.add(name)
    archive = git_in_docker(image, workspace, ["archive", "--format=tar", commit])
    files = {}
    with tarfile.open(fileobj=io.BytesIO(archive), mode="r:") as reader:
        for item in reader:
            if item.isdir():
                continue
            if not item.isfile() or item.name not in filenames or item.size > FILE_LIMIT:
                raise ValueError("Commit contains an unsupported or oversized file")
            files[item.name] = reader.extractfile(item).read()
    if set(files) != filenames:
        raise ValueError("Archived files differ from the Git tree")
    return files


def working_snapshot(workspace):
    files, total = {}, 0
    for folder, directories, filenames in os.walk(workspace, followlinks=False):
        directories[:] = [name for name in directories if name not in {".git", "__pycache__", ".pytest_cache"}]
        root = workspace.joinpath(folder)
        for name in directories:
            node = root / name
            if node.is_symlink() or not valid_path(node.relative_to(workspace).as_posix()):
                raise ValueError("Snapshot contains a symlink or unsupported directory name")
        for name in filenames:
            if name.endswith(".pyc"):
                continue
            node = root / name
            relative = node.relative_to(workspace).as_posix()
            info = node.lstat()
            if not valid_path(relative) or not stat.S_ISREG(info.st_mode) or info.st_size > FILE_LIMIT:
                raise ValueError("Snapshot contains a symlink, unsupported path or oversized file")
            total += info.st_size
            if total > ARCHIVE_LIMIT:
                raise ValueError("Workspace exceeds the pack limit")
            files[relative] = node.read_bytes()
    return files


def execute(image, code, inputs, command, target="output.csv", timeout=45, check=True):
    bundle = io.BytesIO()
    with ZipFile(bundle, "w", compression=ZIP_DEFLATED) as z:
        for path, data in code.items():
            z.writestr("code/" + path, data)
        for path, data in inputs.items():
            z.writestr("fixtures/" + path, data)
    # Use a private name so a timed-out Docker client cannot leave the process behind.
    name = f"halo-grade-{uuid.uuid4().hex[:16]}"
    try:
        process = docker(
            [
                "run",
                "--rm",
                "-i",
                "--name",
                name,
                *LIMITS,
                image,
                "python",
                "-I",
                "-c",
                ENTRY_DRIVER,
                json.dumps(command),
                target,
                str(timeout),
            ],
            input=bundle.getvalue(),
            capture_output=True,
            timeout=timeout + 20,
        )
        if process.returncode:
            raise RuntimeError(f"Grading sandbox failed (exit {process.returncode})")
        report = json.loads(process.stdout)
        if check and report["returncode"] != 0:
            raise RuntimeError(f"Snapshot command failed (exit {report['returncode']})")
        return base64.b64decode(report["result"], validate=True), report["seconds"], report["cpu_seconds"]
    finally:
        docker(["rm", "-f", name], capture_output=True, timeout=10)


def csv_bytes(table, exclude=()):
    fields = [key for key in table[0] if key not in exclude]
    output = io.StringIO(newline="")
    writer = csv.DictWriter(output, fieldnames=fields, extrasaction="ignore", lineterminator="\n")
    writer.writeheader()
    writer.writerows(table)
    return output.getvalue().encode()


def csv_rows(data):
    stream = io.StringIO(data.decode("utf-8"), newline="")
    reader = csv.DictReader(stream)
    if not reader.fieldnames or len(set(reader.fieldnames)) != len(reader.fieldnames):
        raise ValueError("Invalid CSV header")
    rows = list(reader)
    if any(None in row or None in row.values() for row in rows):
        raise ValueError("Wrong number of CSV fields")
    return rows
