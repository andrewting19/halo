#!/usr/bin/env python
"""competition/eval/eval_audit.py end to end on CPU: a scripted OpenAI-compatible server audits the 16 synthetic cases
through the real workspace_audit environment, and the summary carries the audit metrics a correct auditor earns."""

import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from competition.eval import eval_audit
from competition.eval.synthetic_audit_cases import build_cases, eval_row

pytestmark = pytest.mark.cpu

CASES = build_cases()
FLAWED_BY_TASK = {case.task: case for case in CASES if case.flawed}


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
    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_address[1]}/v1"
    server.shutdown()


def test_a_correct_auditor_scores_perfectly_over_two_seeds(tmp_path, monkeypatch, scripted_server):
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
            scripted_server,
            "--api_key",
            "test",
            "--seeds",
            "0",
            "1",
            "--output_dir",
            str(output_dir),
            "--max_workers",
            "4",
        ],
    )
    eval_audit.main()

    summary = json.loads((output_dir / "summary.json").read_text())
    assert summary["seeds"] == [0, 1]
    metrics = summary["aggregate"]
    assert metrics["episodes"]["mean"] == 16
    for name in ("accuracy", "precision", "recall", "f1", "verbatim_quote_rate", "localization_rate", "solve_rate"):
        assert metrics[name]["mean"] == pytest.approx(1.0), name
    assert metrics["false_positive_rate"]["mean"] == 0.0
    assert metrics["brier"]["mean"] == pytest.approx(0.01)
    assert metrics["mean_tool_calls"]["mean"] == 2.0
    # Three requests per episode, each one timed.
    assert metrics["requests"]["mean"] == 48
    assert metrics["mean_request_latency_s"]["mean"] > 0
    first_line = (output_dir / "seed0" / "trajectories.jsonl").read_text().splitlines()[0]
    assert json.loads(first_line)["type"] == "meta"
