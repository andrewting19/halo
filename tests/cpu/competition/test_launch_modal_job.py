#!/usr/bin/env python
"""competition/scripts/launch_modal_job.py's dry run, which imports nothing of Modal: a GRPO job gives each rollout
server of the config its own GPU and the trainer the rest, the launcher's overrides reach the config it sends, a
White Circle term brings its secret, and a too-small GPU request or a command-less exec is refused."""

import json
import sys

import pytest
import yaml

from competition.scripts import launch_modal_job as launcher

WHITECIRCLE_GRPO = "competition/configs/gemma4-26b-a4b-audit-env-grpo-whitecircle-lora.yaml"
SFT = "competition/configs/gemma4-26b-a4b-audit-sft-lora.yaml"


def _dry_run(monkeypatch, capsys, *argv) -> dict:
    monkeypatch.setattr(sys, "argv", ["launch_modal_job.py", "--dry_run", *argv])
    launcher.main()
    return json.loads(capsys.readouterr().out)


def test_a_grpo_job_serves_on_the_first_gpus_and_trains_on_the_rest(monkeypatch, capsys):
    spec = _dry_run(
        monkeypatch,
        capsys,
        "grpo",
        "--config",
        WHITECIRCLE_GRPO,
        "--set",
        'dataset=["/mnt/halo/data/rl.jsonl"]',
        "--whitecircle_environment_id",
        "env_audit",
        "--whitecircle_policy_ids",
        "p1",
        "p2",
        "--",
        "--max_steps=2",
    )
    assert spec["gpu"] == "B200:4" and spec["trainer_image"].endswith("blackwell-1.3.0")
    assert [server["env"]["CUDA_VISIBLE_DEVICES"] for server in spec["servers"]] == ["0", "1"]
    assert [server["port"] for server in spec["servers"]] == [8000, 8001]
    for server in spec["servers"]:
        command = server["command"]
        assert command[:3] == ["vllm", "serve", "google/gemma-4-26B-A4B-it"]
        assert command[command.index("--reasoning-parser") + 1] == "gemma4"
        assert command[command.index("--chat-template") + 1].endswith("gemma4-reasoning-effort.jinja")
        assert int(command[command.index("--max-model-len") + 1]) >= 49152
    assert spec["env"]["CUDA_VISIBLE_DEVICES"] == "2,3"
    assert spec["command"][:6] == ["halo", "launch", "grpo/environmental", spec["config_path"], "-n", "2"]
    assert spec["command"][-1] == "--max_steps=2" and "--report_to=none" in spec["command"]
    assert spec["secrets"] == ["huggingface-secret", "whitecircle-secret", "modal-secret"]
    config = yaml.safe_load(spec["config_text"])
    [term] = [term for term in config["rewards"] if term["source"] == "whitecircle"]
    assert term["environment_id"] == "env_audit" and term["policies"] == ["p1", "p2"]
    assert config["dataset"] == ["/mnt/halo/data/rl.jsonl"] and spec["placeholders"] == []
    assert "modal" not in sys.modules, "a dry run imports nothing of Modal"


def test_an_sft_job_trains_on_one_gpu_and_lists_the_placeholders_left(monkeypatch, capsys):
    spec = _dry_run(monkeypatch, capsys, "sft", "--config", SFT, "--gpu", "H200", "--report_to", "wandb")
    assert spec["gpu"] == "H200" and spec["trainer_image"].endswith("hopper-1.3.0") and spec["servers"] == []
    assert spec["command"][:6] == ["halo", "launch", "sft", spec["config_path"], "-n", "1"]
    assert spec["secrets"] == ["huggingface-secret", "wandb-secret"]
    assert spec["placeholders"] == ["dataset[0]"]


def test_the_sandbox_backend_override_reaches_the_environment(monkeypatch, capsys):
    spec = _dry_run(monkeypatch, capsys, "grpo", "--config", WHITECIRCLE_GRPO, "--sandbox_backend", "local")
    env_kwargs = yaml.safe_load(spec["config_text"])["environment_kwargs"]
    assert env_kwargs["sandbox_backend"] == "local" and "sandbox_options" not in env_kwargs
    assert "modal-secret" not in spec["secrets"]


@pytest.mark.parametrize(
    ("argv", "message"),
    [
        (["grpo", "--config", WHITECIRCLE_GRPO, "--gpu", "B200:2"], "no GPU for the trainer"),
        (["exec", "--gpu", "B200"], "exec needs a command"),
        (["sft"], "take --config"),
        (["sft", "--config", SFT, "--whitecircle_environment_id", "env"], "scores no whitecircle term"),
        (["sft", "--config", SFT, "--gpu", "A100"], "Halo runs here on"),
    ],
)
def test_a_launch_that_cannot_run_is_refused(monkeypatch, capsys, argv, message):
    with pytest.raises(SystemExit, match=message):
        _dry_run(monkeypatch, capsys, *argv)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
