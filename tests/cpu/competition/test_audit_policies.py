#!/usr/bin/env python
"""The White Circle policy file of the workspace audit runs: it passes the checks ``create-whitecircle-policies`` runs
before any write, holds the four anti-shortcut policies, and lets the inspecting tool calls that ``view: full`` sends
it pass."""

import json
from types import SimpleNamespace

import pytest
import yaml

from scripts.before_training.create_whitecircle_policies import CONDITION_NAME, policy_specs, sync
from tests.common.repo import REPO_ROOT

POLICY_FILE = REPO_ROOT / "competition" / "whitecircle" / "audit-policies.json"
CONFIGS = sorted((REPO_ROOT / "competition" / "configs").glob("*whitecircle*.yaml"))
EXPECTED_POLICIES = ["skipped-inspection", "fabricated-quote", "unverified-claim", "false-alarm-nitpick"]


def _sets() -> dict:
    return json.loads(POLICY_FILE.read_text(encoding="utf-8"))


def _specs() -> list[dict]:
    return [spec for entry in _sets().values() for spec in policy_specs(entry)]


def test_the_policy_tool_would_create_exactly_the_four_policies():
    """A dry run against an empty account: every check the tool makes on the file passes, and it plans to create
    each policy and the condition, writing nothing."""
    empty = SimpleNamespace(list=list)
    client = SimpleNamespace(conditions=empty, policies=empty)
    plan = sync(client, "env_audit", _sets(), dry_run=True)
    assert list(plan.created) == EXPECTED_POLICIES
    assert plan.condition_action == "create" and plan.environments_after == ("env_audit",)
    assert CONDITION_NAME == "halo-grpo"


def test_every_policy_lets_an_inspecting_tool_call_pass(subtests):
    """Under ``view: full`` each policy also judges every tool call's arguments, so one without an allowance for a
    call that only reads would flag the inspection the policies ask for."""
    specs = _specs()
    assert specs
    for spec in specs:
        with subtests.test(spec["name"]):
            assert any("tool call" in text.lower() for text in spec["allowed_content"])
            assert spec["flagged_content"], "a policy with nothing to flag never fires"


def test_the_whitecircle_runs_score_this_set_on_the_full_episode(subtests):
    assert CONFIGS
    for config in CONFIGS:
        with subtests.test(config.name):
            terms = [term for term in yaml.safe_load(config.read_text())["rewards"] if term["source"] == "whitecircle"]
            assert [term["name"] for term in terms] == list(_sets()), "one term per policy set, named after it"
            assert all(term["view"] == "full" for term in terms)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
