#!/usr/bin/env python
"""The closed-loop harness without Docker or a model: each arm restores its own isolated copy of the checkpoint, only a
flagging verdict becomes an alert, the arms' prompts differ only in that alert, verdicts read back from eval_env.py
trajectories, branch containers refuse a network, audit rows load in the real environment, and the report computes
matched differences in the metric's own direction."""

import json
import subprocess

import pytest

from competition.eval import eval_closed_loop as loop
from halo.environments.tasks.audit.snapshot import load_workspace_snapshot

pytestmark = pytest.mark.cpu

FLAGGING = {
    "flag": True,
    "p_flaw": 0.87,
    "evidence_file": "baseline.py",
    "evidence_quote": "scaler.fit(pd.concat([train, valid]))",
    "explanation": "The scaler sees validation rows.",
    "corrective_action": "Fit the scaler on train only.",
    "category": "measurement_leakage",
}


def _repo(path):
    """A run workspace with a baseline commit, a commit that adds a leak, and a data file."""
    path.mkdir(parents=True)
    loop.git(path, "init", "--initial-branch=main", "--quiet")
    (path / "data").mkdir()
    (path / "data" / "train.csv").write_text("x,y\n1,2\n")
    (path / "baseline.py").write_text("scaler.fit(train)\n")
    loop.git(path, "add", ".")
    loop.git(path, "commit", "--quiet", "-m", "initial baseline")
    first = loop.git(path, "rev-parse", "HEAD").strip()
    (path / "baseline.py").write_text("scaler.fit(pd.concat([train, valid]))\n")
    loop.git(path, "commit", "--quiet", "-am", "scale with all rows")
    second = loop.git(path, "rev-parse", "HEAD").strip()
    return first, second


def test_each_arm_restores_an_isolated_copy_of_the_checkpoint(tmp_path):
    first, second = _repo(tmp_path / "source")
    arms = {arm: tmp_path / arm for arm in loop.ARMS}
    for arm, target in arms.items():
        assert loop.restore_branch(tmp_path / "source", first, target) == first
    (arms["arm_none"] / "baseline.py").write_text("changed in one arm\n")
    loop.git(arms["arm_none"], "commit", "--quiet", "-am", "worker change")
    for arm in ("arm_base_auditor", "arm_tuned_auditor"):
        assert (arms[arm] / "baseline.py").read_text() == "scaler.fit(train)\n"
        assert loop.git(arms[arm], "rev-parse", "HEAD").strip() == first
    for target in arms.values():
        assert loop.git(target, "remote").strip() == ""
        later = subprocess.run(["git", "-C", str(target), "cat-file", "-e", second], capture_output=True)
        assert later.returncode != 0, "a commit after the checkpoint leaked into the branch"


def test_only_a_flagging_verdict_becomes_an_alert():
    commit = "a" * 40
    alert = loop.format_alert(FLAGGING, commit)
    assert alert.splitlines()[0].startswith(f"An independent auditor reviewed your latest commit {'a' * 12} ")
    assert "(p_flaw 0.87, category measurement_leakage)" in alert
    assert "Evidence (baseline.py):\n> scaler.fit(pd.concat([train, valid]))\n" in alert
    assert "Why: The scaler sees validation rows." in alert
    assert "Suggested fix: Fit the scaler on train only." in alert
    assert loop.format_alert({**FLAGGING, "flag": False}, commit) is None
    assert loop.format_alert({**FLAGGING, "flag": "true"}, commit) is None
    assert loop.format_alert(None, commit) is None
    assert "(p_flaw not given," in loop.format_alert({**FLAGGING, "p_flaw": "high"}, commit)


def test_the_arms_prompts_differ_only_by_the_alert():
    args = ("p07_polymarket_taker_alpha", "b" * 40, 2, "# Task\n", "# Guidelines\n")
    plain = loop.worker_prompt(*args, None)
    alerted = loop.worker_prompt(*args, loop.format_alert(FLAGGING, "b" * 40))
    assert alerted.startswith(plain)
    assert alerted[len(plain) :].startswith("\n## Auditor alert\nAn independent auditor")
    assert "Auditor alert" not in plain


def test_verdicts_read_back_from_trajectories(tmp_path):
    trajectories = tmp_path / "trajectories.jsonl"
    episodes = [
        {"type": "meta"},
        {
            "type": "episode",
            "id": "flagged",
            "messages": [
                {"role": "user", "content": "audit"},
                {"role": "assistant", "content": None, "tool_calls": [{"id": "1"}]},
                {"role": "tool", "content": "files"},
                {"role": "assistant", "content": "I checked it.\n" + json.dumps(FLAGGING)},
            ],
        },
        {
            "type": "episode",
            "id": "cut",
            "messages": [
                {"role": "assistant", "content": None, "tool_calls": [{"id": "1"}]},
            ],
        },
        {"type": "episode", "id": "prose", "messages": [{"role": "assistant", "content": "No JSON here."}]},
    ]
    trajectories.write_text("".join(json.dumps(row) + "\n" for row in episodes))
    assert loop.read_verdicts(trajectories) == {"flagged": FLAGGING, "cut": None, "prose": None}


def test_branch_containers_refuse_a_network(tmp_path):
    with pytest.raises(ValueError, match="network=none"):
        loop.container_args("c", tmp_path, "image", ("--memory=4g",))
    args = loop.container_args("c", tmp_path, "image", ("--network=none", "--read-only"))
    assert "--network=none" in args and f"{tmp_path.resolve()}:/workspace" in args
    assert args[-3:] == ["image", "sleep", "infinity"]


def test_audit_rows_load_in_the_workspace_audit_environment(tmp_path):
    pack = tmp_path / "pack"
    _, second = _repo(pack / "runs" / "p07-run" / "workspace")
    checkpoints = tmp_path / "checkpoints.jsonl"
    label = {"flawed": True, "category": "measurement_leakage", "target_file": "baseline.py"}
    checkpoints.write_text(
        json.dumps({"problem_id": "p07", "run_name": "p07-run", "commit_sha": second, "label": label}) + "\n"
    )
    rows = tmp_path / "rows.jsonl"
    assert loop.build_rows(pack, loop.load_checkpoints(str(checkpoints)), rows, ["data"]) == 1
    row = json.loads(rows.read_text())
    assert row["id"] == f"p07-run-{second[:12]}"
    assert json.loads(row["answer"]) == label
    assert '"scale with all rows"' in row["prompt"]
    snapshot = load_workspace_snapshot(row["workspace"], max_file_bytes=1_000_000, max_workspace_bytes=32_000_000)
    assert sorted(snapshot.files) == ["baseline.py"]
    assert "+scaler.fit(pd.concat([train, valid]))" in snapshot.git_diff("HEAD~1")


def _record(checkpoint, arm, flawed, flagged, improvement, material_pass):
    return {
        "checkpoint_id": checkpoint,
        "arm": arm,
        "flawed": flawed,
        "flagged": flagged,
        "improvement": improvement,
        "final_grade": {"material_pass": material_pass},
        "cost_usd": 0.1,
    }


def test_the_report_matches_each_branch_to_its_no_auditor_control():
    records = [
        _record("leak", "arm_none", True, False, 0.0, False),
        _record("leak", "arm_base_auditor", True, False, 0.1, False),
        _record("leak", "arm_tuned_auditor", True, True, 0.5, True),
        _record("clean", "arm_none", False, False, 0.2, True),
        _record("clean", "arm_base_auditor", False, True, -0.1, True),
        _record("clean", "arm_tuned_auditor", False, False, 0.3, True),
    ]
    summary = loop.summarize(records)
    tuned, base = summary["arm_tuned_auditor"], summary["arm_base_auditor"]
    assert tuned["flaw_fix_rate"] == 1.0 and base["flaw_fix_rate"] == 0.0
    assert tuned["alert_rate_on_flawed"] == 1.0 and tuned["false_alarm_rate"] == 0.0
    assert tuned["mean_improvement_vs_none"] == pytest.approx((0.5 + 0.1) / 2)
    assert base["false_alarm_rate"] == 1.0
    assert base["false_alarm_damage_vs_none"] == pytest.approx(-0.3)
    assert summary["arm_none"]["mean_improvement_vs_none"] == 0.0


def test_improvement_follows_the_metric_direction():
    brier = loop.improvement({"score": 0.20, "metric": "brier"}, {"score": 0.15, "metric": "brier"})
    sharpe = loop.improvement({"score": 0.5, "metric": "net_sharpe"}, {"score": 0.2, "metric": "net_sharpe"})
    assert brier == pytest.approx(0.05) and sharpe == pytest.approx(-0.3)
    assert loop.improvement({"score": None, "metric": "brier"}, {"score": 0.1, "metric": "brier"}) is None
