#!/usr/bin/env python
"""The general-capability check's items and graders: four groups, a correct reply passes each grader kind and a wrong
one fails it, each reply keeps its finish reason and token usage, thinking raises the token default, the public suite
builds its lm-evaluation-harness command with no key in it, and ``--compare`` fails on a group that drops past the
limit."""

import json
from types import SimpleNamespace

import pytest

from competition.eval import eval_general_check as check
from competition.eval.synthetic_audit_cases import build_cases


def _item(prompt_start: str) -> dict:
    return next(entry for entry in check.ITEMS if entry["prompt"].startswith(prompt_start))


def test_the_suite_has_48_items_in_four_groups():
    counts = {}
    for entry in check.ITEMS:
        counts[entry["category"]] = counts.get(entry["category"], 0) + 1
    assert counts == {"instruction": 14, "knowledge": 12, "math": 12, "tools": 10}


def test_no_item_shares_text_with_the_synthetic_audit_cases():
    audit_text = " ".join(case.task + " ".join(case.files.values()) for case in build_cases()).lower()
    assert not [entry["prompt"] for entry in check.ITEMS if entry["prompt"].lower() in audit_text]


@pytest.mark.parametrize(
    ("prompt_start", "right", "wrong"),
    [
        ("Reply with exactly the word READY", "READY", "Ready!"),
        ("Return a JSON object", '```json\n{"city": "Paris", "country": "France"}\n```', '{"city": "Paris"}'),
        ("Answer in exactly five words", "It measures the air temperature.", "Temperature."),
        ("Reply in all uppercase", "EARTH", "Earth"),
        ("Start your reply with 'Answer:'", "Answer: Au", "The symbol is Au"),
        ("Reply with a Markdown bullet list", "- apple\n- pear\n- plum", "- apple\n- pear"),
        ("List the three primary colors", "red, green, blue", "red, yellow, blue"),
        ("What is the chemical symbol for sodium", "Na", "Nat"),
        ("Write 3/4 + 1/8", "3/4 = 0.75, so the sum is 0.875", "0.85"),
        ("A box holds 12 eggs", "100 / 12 = 8.33, so 9", "8.33"),
    ],
)
def test_text_graders(prompt_start, right, wrong):
    entry = _item(prompt_start)
    assert check.grade(entry, right, [])
    assert not check.grade(entry, wrong, [])


def test_tool_graders():
    weather = _item("What's the weather in Berlin")
    assert check.grade(weather, "", [{"name": "get_weather", "arguments": {"city": "Berlin", "unit": "celsius"}}])
    assert not check.grade(
        weather, "", [{"name": "get_weather", "arguments": {"city": "Berlin", "unit": "fahrenheit"}}]
    )
    assert not check.grade(weather, "It is sunny.", [])
    no_tool = _item("What is 2 + 2?")
    assert check.grade(no_tool, "4", [])
    assert not check.grade(no_tool, "", [{"name": "convert_currency", "arguments": {}}])


def test_compare_fails_on_a_group_that_drops_past_the_limit(tmp_path):
    base, candidate = tmp_path / "base.json", tmp_path / "candidate.json"
    base.write_text(json.dumps({"accuracy": {"math": 0.9, "tools": 0.8, "overall": 0.85}}))
    candidate.write_text(json.dumps({"accuracy": {"math": 0.9, "tools": 0.7, "overall": 0.8}}))
    assert check.compare(str(base), str(candidate), max_drop=0.05) == 1
    assert check.compare(str(base), str(candidate), max_drop=0.2) == 0


def test_a_reply_keeps_its_finish_reason_and_token_usage():
    reply = SimpleNamespace(
        choices=[SimpleNamespace(finish_reason="length", message=SimpleNamespace(content="REA", tool_calls=None))],
        usage=SimpleNamespace(prompt_tokens=21, completion_tokens=512),
    )
    requests = []

    def create(**request):
        requests.append(request)
        return reply

    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    result = check.ask(client, "m", _item("Reply with exactly the word READY"), seed=0, max_tokens=512, extra_body={})
    assert result["finish_reason"] == "length" and not result["passed"]
    assert (result["prompt_tokens"], result["completion_tokens"]) == (21, 512)
    assert requests[0]["max_tokens"] == 512


def test_thinking_raises_the_default_token_budget_and_an_explicit_one_wins():
    thinking = {"chat_template_kwargs": {"enable_thinking": True}}
    assert check.resolve_max_tokens(None, {}) == 512
    assert check.resolve_max_tokens(None, thinking) == 2048
    assert check.resolve_max_tokens(4096, thinking) == 4096


def test_the_public_suite_scores_generative_tasks_on_the_same_endpoint():
    command = check.public_suite_command(
        "http://localhost:8000/v1/", "base", "gsm8k,ifeval,mmlu_generative", "/out/public", 2048, 200
    )
    assert command[:3] == ["lm_eval", "--model", "local-chat-completions"]
    assert "base_url=http://localhost:8000/v1/chat/completions" in command[command.index("--model_args") + 1]
    assert command[command.index("--tasks") + 1] == "gsm8k,ifeval,mmlu_generative"
    assert command[command.index("--gen_kwargs") + 1] == "temperature=0,max_gen_toks=2048"
    assert command[-2:] == ["--limit", "200"] and "--apply_chat_template" in command


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
