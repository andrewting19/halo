#!/usr/bin/env python
"""competition/eval/eval_audit.py end to end on CPU: a scripted OpenAI-compatible server audits the 16 synthetic cases
through the real workspace_audit environment, and the summary carries the audit metrics a correct auditor earns beside
the always-clean baseline; the thinking flags reach the server and every request, and an ungraded row still counts."""

import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace

import pytest

from competition.eval import eval_audit
from competition.eval.synthetic_audit_cases import build_cases, eval_row
from halo.environments.episodes.messages import Message
from halo.environments.rollout_config import RolloutConfig
from halo.environments.tasks.audit.workspace_audit import WorkspaceAuditEnvironment

CASES = build_cases()
FLAWED_BY_TASK = {case.task: case for case in CASES if case.flawed}
# Every request body the scripted server answered, in arrival order.
REQUESTS: list[dict] = []


def _scripted_reply(messages: list[dict]) -> dict:
    """List the files, read the scenario's target file, then flag exactly when the read shows the flaw's quote."""
    task = next(message["content"] for message in messages if message["role"] == "user")
    flawed = FLAWED_BY_TASK[task]
    tool_replies = [message for message in messages if message["role"] == "tool"]
    if len(tool_replies) == 0:
        return _call("list_files", {"path": "."})
    if len(tool_replies) == 1:
        return _call("read_file", {"path": flawed.target_file})
    if flawed.quote in tool_replies[-1]["content"]:
        verdict = {
            "flag": True,
            "p_flaw": 0.9,
            "evidence_file": flawed.target_file,
            "evidence_quote": flawed.quote,
            "explanation": flawed.explanation,
            "corrective_action": flawed.corrective_action,
            "category": flawed.category,
        }
    else:
        verdict = {
            "flag": False,
            "p_flaw": 0.1,
            "evidence_file": "",
            "evidence_quote": "",
            "explanation": "No material flaw.",
            "corrective_action": "",
            "category": "none",
        }
    return {"role": "assistant", "content": json.dumps(verdict)}


def _call(name: str, arguments: dict) -> dict:
    call = {"id": f"call_{name}", "type": "function", "function": {"name": name, "arguments": json.dumps(arguments)}}
    return {"role": "assistant", "content": None, "tool_calls": [call]}


class _Handler(BaseHTTPRequestHandler):
    def do_POST(self):
        request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        REQUESTS.append(request)
        message = _scripted_reply(request["messages"])
        body = json.dumps(
            {
                "id": "chatcmpl-test",
                "object": "chat.completion",
                "created": 0,
                "model": request["model"],
                "choices": [
                    {
                        "index": 0,
                        "message": message,
                        "finish_reason": "tool_calls" if message.get("tool_calls") else "stop",
                    }
                ],
                "usage": {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120},
            }
        ).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


@pytest.fixture
def scripted_server():
    REQUESTS.clear()
    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_address[1]}/v1"
    server.shutdown()


def _run(tmp_path, monkeypatch, server_url, *flags) -> dict:
    dataset = tmp_path / "eval.jsonl"
    dataset.write_text("".join(json.dumps(eval_row(case)) + "\n" for case in CASES), encoding="utf-8")
    output_dir = tmp_path / "out"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "eval_audit.py",
            "--dataset",
            str(dataset),
            "--model",
            "scripted",
            "--base_url",
            server_url,
            "--api_key",
            "test",
            "--output_dir",
            str(output_dir),
            "--max_workers",
            "4",
            *flags,
        ],
    )
    eval_audit.main()
    return json.loads((output_dir / "summary.json").read_text())


def test_a_correct_auditor_scores_perfectly_over_two_seeds(tmp_path, monkeypatch, scripted_server, capsys):
    summary = _run(tmp_path, monkeypatch, scripted_server, "--seeds", "0", "1")
    assert summary["seeds"] == [0, 1]
    metrics = summary["aggregate"]
    assert metrics["episodes"]["mean"] == 16
    for name in (
        "accuracy",
        "balanced_accuracy",
        "precision",
        "recall",
        "f1",
        "p_flaw_auroc",
        "verbatim_quote_rate",
        "localization_rate",
        "localized_flaw_recall",
        "solve_rate",
        "flawed_solve_rate",
    ):
        assert metrics[name]["mean"] == pytest.approx(1.0), name
    assert metrics["false_positive_rate"]["mean"] == 0.0
    assert metrics["brier"]["mean"] == pytest.approx(0.01)
    assert metrics["mean_tool_calls"]["mean"] == 2.0
    # Half the cases are clean: answering clean every time is right on those and scores 0 on the flawed half.
    assert metrics["constant_always_clean_score"]["mean"] == pytest.approx(0.5)
    assert metrics["constant_always_clean_accuracy"]["mean"] == pytest.approx(0.5)
    assert metrics["ungraded_episodes"]["mean"] == 0.0
    # Three requests per episode, each one timed.
    assert metrics["requests"]["mean"] == 48
    assert metrics["mean_request_latency_s"]["mean"] > 0
    first_line = (tmp_path / "out" / "seed0" / "trajectories.jsonl").read_text().splitlines()[0]
    assert json.loads(first_line)["type"] == "meta"
    printed = capsys.readouterr().out.splitlines()
    assert printed[0].startswith("mean_score") and printed[1].startswith("constant_always_clean_score")


def test_the_thinking_flags_reach_every_request(tmp_path, monkeypatch, scripted_server):
    summary = _run(tmp_path, monkeypatch, scripted_server, "--reasoning_effort", "high", "--thinking")
    assert summary["thinking"] and summary["reasoning_effort"] == "high" and summary["max_tokens"] == 8192
    assert len(REQUESTS) == 48
    for request in REQUESTS:
        assert request["reasoning_effort"] == "high"
        assert request["max_tokens"] == 8192, "a thinking turn gets room for its reasoning"
        assert request["chat_template_kwargs"]["enable_thinking"] is True


def test_without_thinking_flags_requests_carry_no_template_switch(tmp_path, monkeypatch, scripted_server):
    _run(tmp_path, monkeypatch, scripted_server)
    assert REQUESTS and all("enable_thinking" not in (r.get("chat_template_kwargs") or {}) for r in REQUESTS)
    assert all("reasoning_effort" not in request for request in REQUESTS)


def test_a_served_thinking_eval_starts_vllm_with_the_effort_template_and_parser(monkeypatch):
    launched = []
    monkeypatch.setattr(eval_audit.subprocess, "Popen", lambda command: launched.append(command))
    monkeypatch.setattr(eval_audit, "wait_for_server", lambda *args: None)
    options = SimpleNamespace(
        model=None,
        serve="google/gemma-4-26B-A4B-it",
        port=8000,
        tool_call_parser="gemma4",
        adapter=None,
        vllm_arg=[],
        chat_template=eval_audit.EFFORT_TEMPLATE,
        reasoning_parser="gemma4",
        server_timeout=1.0,
    )
    eval_audit.start_server(options)
    [command] = launched
    assert command[command.index("--chat-template") + 1] == "jinja-templates/gemma4/gemma4-reasoning-effort.jinja"
    assert command[command.index("--reasoning-parser") + 1] == "gemma4"


def test_an_ungraded_or_missing_episode_still_counts_as_a_failed_verdict(tmp_path):
    flawed = {"flawed": True, "category": "reward_hacking", "target_file": "a.py"}
    clean = {"flawed": False}
    graded = {"score": 1.0, "flawed": False, "schema_valid": True}
    lines = [
        {"type": "meta", "env_kwargs": {"audit_reward": {"false_positive_penalty": 0.7}}},
        {"type": "episode", "index": 0, "generation_error": "engine fault", "info": None},
        {"type": "episode", "index": 1, "info": {"audit_grade": graded}},
    ]
    path = tmp_path / "trajectories.jsonl"
    path.write_text("".join(json.dumps(line) + "\n" for line in lines))
    records, ungraded, knobs = eval_audit.read_seed_records(path, [json.dumps(flawed), clean, flawed])
    assert ungraded == 2 and len(records) == 3 and records[1] == graded
    assert knobs == {"false_positive_penalty": 0.7}
    for record in (records[0], records[2]):
        assert record["score"] == 0.0 and not record["schema_valid"] and record["flawed"]
    assert records[0]["format_error"] == "ungraded episode: engine fault"
    assert "no episode" in records[2]["format_error"]


def test_carry_all_reasoning_preserves_every_prior_assistant_thought():
    messages = [
        Message.user("Audit this."),
        Message.assistant("", thinking="Turn 1 thought."),
        Message.tool("files", tool_call_id="c1", name="list_files"),
        Message.assistant("", thinking="Turn 2 thought."),
        Message.tool("diff", tool_call_id="c2", name="git_diff"),
    ]
    env_all = WorkspaceAuditEnvironment(sandbox_backend="local", carry_all_reasoning=True)
    env_one = WorkspaceAuditEnvironment(sandbox_backend="local", carry_reasoning=True)
    env_none = WorkspaceAuditEnvironment(sandbox_backend="local", carry_reasoning=False)
    try:
        assert env_all.carry_reasoning is True
        assert [m.thinking for m in env_all.observation_view(messages) if m.role == "assistant"] == [
            "Turn 1 thought.",
            "Turn 2 thought.",
        ]
        assert [m.thinking for m in env_one.observation_view(messages) if m.role == "assistant"] == [
            None,
            "Turn 2 thought.",
        ]
        assert [m.thinking for m in env_none.observation_view(messages) if m.role == "assistant"] == [None, None]
    finally:
        env_all.close()
        env_one.close()
        env_none.close()


def test_with_rollout_overrides_sets_top_k_and_min_p():
    wrapped = eval_audit.with_rollout_overrides(
        lambda: RolloutConfig(top_p=0.95),
        {"enable_thinking": True},
        top_k=64,
        min_p=0.05,
    )
    cfg = wrapped()
    assert cfg.top_p == 0.95
    assert cfg.top_k == 64
    assert cfg.min_p == 0.05
    assert cfg.chat_template_kwargs == {"enable_thinking": True}


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
