#!/usr/bin/env python
"""The workspace audit training configs: each parses through its entry script with no key the parser would set the
same, each environmental one builds ``workspace_audit`` and reads the ``workspace`` column, the two E4B GRPO arms of
the White Circle ablation differ only in that term, and each follows the Gemma 4 template and attention rules."""

import pytest
import transformers.training_args
import yaml

from halo.configs.grpo_environmental import EnvironmentConfig
from halo.configs.parser import _load_yaml
from halo.environments.registry import build_environment
from halo.environments.sandbox.base import SandboxExecutor
from halo.environments.tasks.audit.workspace_audit import WorkspaceAuditEnvironment
from tests.common.repo import REPO_ROOT
from tests.cpu.config.test_examples_parse import _INTENT_KEYS, noop_keys, parser_for

CONFIG_ROOT = REPO_ROOT / "competition" / "configs"
CONFIGS = sorted(CONFIG_ROOT.glob("*.yaml"))
# Entry script (under scripts/training) by the method token of the file name.
_SCRIPTS = {
    "-audit-sft-": "sft.py",
    "-audit-offline-grpo-": "grpo/offline.py",
    "-audit-env-grpo-": "grpo/environmental.py",
}
ENV_CONFIGS = [config for config in CONFIGS if "-audit-env-grpo-" in config.name]


class _UnusedSandbox(SandboxExecutor):
    """Stands in for the configs' bubblewrap backend, which needs a privileged container to build."""

    def open_session(self):  # pragma: no cover - nothing runs here
        raise NotImplementedError


def _script_for(config) -> str:
    [script] = [script for token, script in _SCRIPTS.items() if token in config.name]
    return script


@pytest.fixture(autouse=True)
def _bf16_capable(monkeypatch):
    """``bf16`` is checked against a GPU when the training arguments are built; report a bf16-capable device."""
    monkeypatch.setattr(transformers.training_args, "is_torch_bf16_gpu_available", lambda: True)


def test_the_phase_1_and_phase_2_configs_are_present():
    assert [config.name for config in CONFIGS] == [
        "gemma4-26b-a4b-audit-env-grpo-whitecircle-lora.yaml",
        "gemma4-26b-a4b-audit-sft-lora.yaml",
        "gemma4-e4b-audit-env-grpo-lora.yaml",
        "gemma4-e4b-audit-env-grpo-whitecircle-lora.yaml",
        "gemma4-e4b-audit-offline-grpo-lora.yaml",
        "gemma4-e4b-audit-sft-lora.yaml",
    ]


def test_every_config_parses_through_its_entry_script_and_sets_no_idle_key(subtests):
    for config in CONFIGS:
        with subtests.test(config.name):
            parser = parser_for(_script_for(config))
            parser.parse_yaml_file(str(config))
            idle = [key for key in noop_keys(parser, _load_yaml(str(config))) if key not in _INTENT_KEYS]
            assert not idle, f"{config.name} sets {idle} to what the parser gives them anyway"


def test_every_environmental_config_builds_the_audit_environment_from_its_yaml(subtests):
    assert ENV_CONFIGS
    for config in ENV_CONFIGS:
        with subtests.test(config.name):
            raw = yaml.safe_load(config.read_text(encoding="utf-8"))
            fields = set(EnvironmentConfig.__dataclass_fields__)
            env_config = EnvironmentConfig(**{key: value for key, value in raw.items() if key in fields})
            env = build_environment(
                env_config.environment_type, {**env_config.to_env_config(), "sandbox": _UnusedSandbox()}
            )
            try:
                assert isinstance(env, WorkspaceAuditEnvironment)
                assert env.objective_term is not None, "the audit grade is priced"
            finally:
                env.close()
            assert "workspace" in raw["context_fields"], "the snapshot payload reaches the environment as context"


def test_the_e4b_whitecircle_arm_differs_from_its_control_only_in_the_whitecircle_term():
    def without_arm(name: str) -> dict:
        raw = yaml.safe_load((CONFIG_ROOT / name).read_text(encoding="utf-8"))
        raw["rewards"] = [term for term in raw["rewards"] if term["source"] != "whitecircle"]
        raw.pop("output_dir")
        return raw

    control = without_arm("gemma4-e4b-audit-env-grpo-lora.yaml")
    treated = without_arm("gemma4-e4b-audit-env-grpo-whitecircle-lora.yaml")
    assert control == treated


def test_the_gemma4_template_and_attention_rules_hold(subtests):
    """E4B keeps its stock template; 26B-A4B pins the channel template for SFT and the effort template for RL. Every
    config names SDPA, and every GRPO one takes chunked log-probs for the 262k vocabulary."""
    templates = {
        "gemma4-26b-a4b-audit-sft-lora.yaml": "jinja-templates/gemma4/gemma4-chat.jinja",
        "gemma4-26b-a4b-audit-env-grpo-whitecircle-lora.yaml": "jinja-templates/gemma4/gemma4-reasoning-effort.jinja",
    }
    for config in CONFIGS:
        with subtests.test(config.name):
            raw = yaml.safe_load(config.read_text(encoding="utf-8"))
            assert raw["attn_implementation"] == "sdpa"
            assert raw.get("chat_template") == templates.get(config.name)
            if "-grpo-" in config.name and "-env-" in config.name:
                assert raw["use_chunked_grpo_logprobs"] is True


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
