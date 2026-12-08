# SPDX-License-Identifier: MIT
"""Shared Docker configuration and input validation for the research pack."""

import json
import os
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent
IMAGE = "halo-research-sandbox:v1"
LABEL = "org.halo.research-loop"
IDENTIFIER = re.compile(r"[a-z0-9][a-z0-9_-]{0,47}")
COMMIT = re.compile(r"[0-9a-f]{40}")
PROXY_NAMES = ("HTTP_PROXY", "HTTPS_PROXY", "FTP_PROXY", "ALL_PROXY", "NO_PROXY")
NO_PROXIES = tuple(arg for key in PROXY_NAMES for variable in (key, key.lower()) for arg in ("--env", f"{variable}="))
LIMITS = (
    "--network=none",
    "--memory=4g",
    "--memory-swap=4g",
    "--cpus=2",
    "--cap-drop=ALL",
    "--security-opt=no-new-privileges",
    "--read-only",
    "--pids-limit=128",
    "--tmpfs",
    "/tmp:rw,nosuid,nodev,size=256m,mode=1777",
    "--log-driver=none",
    "-w",
    "/workspace",
    *NO_PROXIES,
)


def safe_id(value):
    if not IDENTIFIER.fullmatch(value):
        raise ValueError("Use 1 to 48 lowercase letters, digits, dashes or underscores.")
    return value


def problem_root(problem, *, pack=None):
    root = (ROOT if pack is None else pack) / "problems" / safe_id(problem)
    if not (root / "workspace/.git").is_dir() or not (root / "hidden_eval/grade.py").is_file():
        raise ValueError(f"Unknown or uninitialized problem: {problem}")
    return root


def run_root(name):
    return ROOT / "runs" / safe_id(name)


def docker(args, **options):
    return subprocess.run(["docker", *args], **options)


def image_id():
    return docker(
        ["image", "inspect", "--format", "{{.Id}}", IMAGE], check=True, capture_output=True, text=True
    ).stdout.strip()


def worker_name(name):
    return f"halo-loop-{safe_id(name)}"


def worker_container(name):
    query = docker(
        ["ps", "-aq", "--filter", f"name=^{worker_name(name)}$", "--filter", f"label={LABEL}={safe_id(name)}"],
        check=True,
        capture_output=True,
        text=True,
    )
    return query.stdout.strip()


def host_git(workspace, *args):
    # Use an empty environment except for executable lookup and Git's public identity.
    return subprocess.run(
        ["git", "-C", str(workspace), *args],
        check=True,
        capture_output=True,
        text=True,
        env={
            "PATH": os.defpath,
            "GIT_CONFIG_NOSYSTEM": "1",
            "GIT_CONFIG_GLOBAL": os.devnull,
            "GIT_AUTHOR_NAME": "Research Pack",
            "GIT_COMMITTER_NAME": "Research Pack",
            "GIT_AUTHOR_EMAIL": "research-pack@example.invalid",
            "GIT_COMMITTER_EMAIL": "research-pack@example.invalid",
        },
    ).stdout.strip()


def run_metadata(name):
    return json.loads((run_root(name) / "run.json").read_text())
