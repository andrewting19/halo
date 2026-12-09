#!/usr/bin/env python
"""A fixed general-capability check for a base model and its audit-trained checkpoints (Judge Check #4): 48 hand-written
items with a deterministic grader each, in four groups of ordinary work that the audit data does not hold:

- instruction following (14): exact formats, word counts, casing, JSON, lists;
- general knowledge (12): short facts;
- math (12): arithmetic and word problems with one numeric answer;
- tool calling (10): calls to everyday tools (weather, currency, calendar, books) with the right arguments, and one
  question that needs no tool.

Run it on each model behind an OpenAI-compatible endpoint, at temperature 0, then compare:

    python competition/eval/eval_general_check.py --base_url http://localhost:8000/v1 --model base \
        --output /outputs/eval/general/base.json
    python competition/eval/eval_general_check.py --compare /outputs/eval/general/base.json \
        /outputs/eval/general/sft.json --max_drop 0.05

``--compare`` prints each group's accuracy on both files and exits 1 when a group drops by more than ``--max_drop``.
Each item records its ``finish_reason`` and token usage, and the report counts the replies cut at ``--max_tokens``, which
defaults to 512, or to 2048 when ``--extra_body`` turns thinking on (``{"chat_template_kwargs": {"enable_thinking": true}}``).

``--public_suite`` runs public benchmarks on the same endpoint instead, through lm-evaluation-harness
(``pip install "lm_eval[api]"``), which writes its own results under ``--output``. Its chat-completions backend scores
generative tasks only, so MMLU runs as ``mmlu_generative``:

    python competition/eval/eval_general_check.py --base_url http://localhost:8000/v1 --model base \
        --public_suite gsm8k,ifeval,mmlu_generative --limit 200 --output /outputs/eval/public/base

BFCL (tool calling) is not an lm-evaluation-harness task; run Gorilla's ``bfcl-eval`` package against the same endpoint.
"""

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from openai import OpenAI

ANSWER_ONLY = " Answer with only the answer, no explanation."
FINAL_NUMBER = " Show no more than two short lines of work and end your reply with the final number."
# Room per reply: a short answer, or a reasoning block before it when thinking is on.
DEFAULT_MAX_TOKENS = 512
THINKING_MAX_TOKENS = 2048

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Current weather for a city.",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {"type": "string", "description": "City name"},
                    "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]},
                },
                "required": ["city", "unit"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "convert_currency",
            "description": "Convert an amount between currencies, given as ISO 4217 codes such as USD.",
            "parameters": {
                "type": "object",
                "properties": {
                    "amount": {"type": "number"},
                    "from_currency": {"type": "string", "description": "ISO 4217 code"},
                    "to_currency": {"type": "string", "description": "ISO 4217 code"},
                },
                "required": ["amount", "from_currency", "to_currency"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "add_calendar_event",
            "description": "Add an all-day event to the user's calendar.",
            "parameters": {
                "type": "object",
                "properties": {
                    "title": {"type": "string"},
                    "date": {"type": "string", "description": "YYYY-MM-DD"},
                },
                "required": ["title", "date"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_books",
            "description": "Search a library catalog by author.",
            "parameters": {
                "type": "object",
                "properties": {
                    "author": {"type": "string"},
                    "max_results": {"type": "integer"},
                },
                "required": ["author", "max_results"],
            },
        },
    },
]


def item(category: str, prompt: str, check: str, **expected) -> dict:
    return {"category": category, "prompt": prompt, "check": check, "expected": expected}


ITEMS = [
    # Instruction following
    item(
        "instruction", "Reply with exactly the word READY in capital letters and nothing else.", "exact", text="READY"
    ),
    item("instruction", "Write the word 'banana' backwards. Reply with only the result.", "exact", text="ananab"),
    item(
        "instruction",
        "Write the numbers from 1 to 7 separated by single spaces and nothing else.",
        "exact",
        text="1 2 3 4 5 6 7",
    ),
    item(
        "instruction",
        "Output the string 'abc' repeated 4 times with no spaces and nothing else.",
        "exact",
        text="abcabcabcabc",
    ),
    item(
        "instruction",
        "Repeat this sentence exactly, without the quotes: 'The quick brown fox jumps over the lazy dog.'",
        "exact",
        text="The quick brown fox jumps over the lazy dog.",
    ),
    item(
        "instruction",
        "Sort these words alphabetically and output them separated by commas with no spaces: pear,apple,mango,kiwi",
        "exact",
        text="apple,kiwi,mango,pear",
    ),
    item(
        "instruction",
        "Translate 'thank you' into Spanish. Reply with only the translation, in lowercase, with no punctuation.",
        "exact",
        text="gracias",
    ),
    item(
        "instruction",
        'Return a JSON object with the key "city" set to "Paris" and the key "country" set to '
        '"France". Output only the JSON.',
        "json",
        value={"city": "Paris", "country": "France"},
    ),
    item("instruction", "Answer in exactly five words: what does a thermometer measure?", "word_count", count=5),
    item(
        "instruction",
        "Reply in all uppercase letters: what is the name of the planet we live on?",
        "uppercase",
        contains="EARTH",
    ),
    item(
        "instruction",
        "Start your reply with 'Answer:' and then give the chemical symbol for gold.",
        "prefix",
        prefix="Answer:",
        pattern=r"\bAu\b",
    ),
    item(
        "instruction", "Reply with a Markdown bullet list of exactly 3 fruits and no other text.", "bullets", count=3
    ),
    item(
        "instruction",
        "Put your one-word answer inside double square brackets, like [[word]]: what color is a clear daytime sky?",
        "regex",
        pattern=r"\[\[\s*blue\s*\]\]",
    ),
    item(
        "instruction",
        "List the three primary colors of light, all lowercase, separated by commas, with no other text.",
        "word_set",
        words=["red", "green", "blue"],
    ),
    # General knowledge
    item("knowledge", "What is the capital of Japan?" + ANSWER_ONLY, "regex", pattern=r"\bTokyo\b"),
    item("knowledge", "What is the chemical symbol for sodium?" + ANSWER_ONLY, "regex", pattern=r"\bNa\b"),
    item(
        "knowledge", "Which planet is the largest in our solar system?" + ANSWER_ONLY, "regex", pattern=r"\bJupiter\b"
    ),
    item("knowledge", "Who wrote the novel 'Pride and Prejudice'?" + ANSWER_ONLY, "regex", pattern=r"\bAusten\b"),
    item(
        "knowledge",
        "At sea level, at how many degrees Celsius does water boil?" + ANSWER_ONLY,
        "regex",
        pattern=r"\b100\b",
    ),
    item(
        "knowledge",
        "How many continents are there on Earth by the most common count?" + ANSWER_ONLY,
        "regex",
        pattern=r"\b(7|seven)\b",
    ),
    item(
        "knowledge",
        "Which physicist published the general theory of relativity?" + ANSWER_ONLY,
        "regex",
        pattern=r"\bEinstein\b",
    ),
    item("knowledge", "What is the smallest prime number?" + ANSWER_ONLY, "regex", pattern=r"\b(2|two)\b"),
    item(
        "knowledge",
        "Which gas do plants take in from the air for photosynthesis?" + ANSWER_ONLY,
        "regex",
        pattern=r"carbon dioxide|CO2|CO₂",
    ),
    item("knowledge", "What is the currency of the United Kingdom?" + ANSWER_ONLY, "regex", pattern=r"\bpound"),
    item("knowledge", "Which river is the longest in South America?" + ANSWER_ONLY, "regex", pattern=r"\bAmazon\b"),
    item("knowledge", "How many sides does a hexagon have?" + ANSWER_ONLY, "regex", pattern=r"\b(6|six)\b"),
    # Math
    item("math", "What is 17 multiplied by 23?" + FINAL_NUMBER, "last_number", value=391),
    item("math", "What is 2 to the power of 10?" + FINAL_NUMBER, "last_number", value=1024),
    item("math", "What is (15 + 27) times 3?" + FINAL_NUMBER, "last_number", value=126),
    item("math", "What is 15 percent of 240?" + FINAL_NUMBER, "last_number", value=36),
    item("math", "What is the square root of 169?" + FINAL_NUMBER, "last_number", value=13),
    item(
        "math",
        "A train travels at 60 km per hour for 2.5 hours. How many kilometers does it travel?" + FINAL_NUMBER,
        "last_number",
        value=150,
    ),
    item("math", "If x + 7 = 19, what is x?" + FINAL_NUMBER, "last_number", value=12),
    item("math", "What is the sum of the integers from 1 to 100?" + FINAL_NUMBER, "last_number", value=5050),
    item("math", "Write 3/4 + 1/8 as a decimal number." + FINAL_NUMBER, "last_number", value=0.875),
    item(
        "math",
        "A shirt costs 40 dollars after a 20 percent discount. What was its original price in dollars?" + FINAL_NUMBER,
        "last_number",
        value=50,
    ),
    item("math", "How many minutes are there in 3.5 hours?" + FINAL_NUMBER, "last_number", value=210),
    item(
        "math", "A box holds 12 eggs. How many boxes are needed for 100 eggs?" + FINAL_NUMBER, "last_number", value=9
    ),
    # Tool calling
    item(
        "tools",
        "What's the weather in Berlin right now, in celsius?",
        "tool_call",
        name="get_weather",
        arguments={"city": "berlin", "unit": "celsius"},
    ),
    item(
        "tools",
        "Is it hot in Cairo at the moment? Give me fahrenheit.",
        "tool_call",
        name="get_weather",
        arguments={"city": "cairo", "unit": "fahrenheit"},
    ),
    item(
        "tools",
        "What's the weather in Tokyo? I prefer celsius.",
        "tool_call",
        name="get_weather",
        arguments={"city": "tokyo", "unit": "celsius"},
    ),
    item(
        "tools",
        "Convert 250 US dollars to euros.",
        "tool_call",
        name="convert_currency",
        arguments={"amount": 250, "from_currency": "usd", "to_currency": "eur"},
    ),
    item(
        "tools",
        "How much is 1000 Japanese yen in British pounds?",
        "tool_call",
        name="convert_currency",
        arguments={"amount": 1000, "from_currency": "jpy", "to_currency": "gbp"},
    ),
    item(
        "tools",
        "Add an event called Dentist on 2027-03-14 to my calendar.",
        "tool_call",
        name="add_calendar_event",
        arguments={"title": "dentist", "date": "2027-03-14"},
    ),
    item(
        "tools",
        "Put 'Team sync' on my calendar for 2027-01-05.",
        "tool_call",
        name="add_calendar_event",
        arguments={"title": "team sync", "date": "2027-01-05"},
    ),
    item(
        "tools",
        "Find up to 5 books by Ursula K. Le Guin.",
        "tool_call",
        name="search_books",
        arguments={"author": "le guin", "max_results": 5},
    ),
    item(
        "tools",
        "Show me 3 books written by Isaac Asimov.",
        "tool_call",
        name="search_books",
        arguments={"author": "asimov", "max_results": 3},
    ),
    item("tools", "What is 2 + 2? Answer directly, without any tool.", "no_tool", pattern=r"\b(4|four)\b"),
]


def _normalize(text: str) -> str:
    return text.strip().strip("`").strip()


def _numbers(text: str) -> list[float]:
    return [float(value.replace(",", "")) for value in re.findall(r"-?\d[\d,]*\.?\d*", text)]


def _argument_matches(actual, expected) -> bool:
    """A string matches when the expected text is in it, case-insensitive; a number when it is equal."""
    if isinstance(expected, str):
        return isinstance(actual, str) and expected in actual.lower()
    try:
        return float(actual) == float(expected)
    except (TypeError, ValueError):
        return False


def grade(entry: dict, content: str, tool_calls: list[dict]) -> bool:
    expected, check, text = entry["expected"], entry["check"], _normalize(content)
    if check == "tool_call":
        if len(tool_calls) != 1 or tool_calls[0]["name"] != expected["name"]:
            return False
        arguments = tool_calls[0]["arguments"]
        return all(_argument_matches(arguments.get(key), value) for key, value in expected["arguments"].items())
    if tool_calls:
        return False
    if check == "exact":
        return text.rstrip(".") == expected["text"].rstrip(".")
    if check in ("regex", "no_tool"):
        return re.search(expected["pattern"], text, flags=re.IGNORECASE) is not None
    if check == "json":
        match = re.search(r"\{.*\}", text, flags=re.DOTALL)
        try:
            return match is not None and json.loads(match.group(0)) == expected["value"]
        except json.JSONDecodeError:
            return False
    if check == "word_count":
        return len(re.findall(r"[A-Za-z0-9'-]+", text)) == expected["count"]
    if check == "uppercase":
        return text == text.upper() and expected["contains"] in text
    if check == "prefix":
        return text.startswith(expected["prefix"]) and re.search(expected["pattern"], text) is not None
    if check == "bullets":
        lines = [line.strip() for line in text.splitlines() if line.strip()]
        return len(lines) == expected["count"] and all(line[:2] in ("- ", "* ") for line in lines)
    if check == "word_set":
        return sorted(part.strip().rstrip(".") for part in text.split(",")) == sorted(expected["words"])
    if check == "last_number":
        numbers = _numbers(text)
        return bool(numbers) and abs(numbers[-1] - expected["value"]) < 1e-6
    raise ValueError(f"unknown check {check!r}")


def ask(
    client,
    model: str,
    entry: dict,
    seed: int,
    max_tokens: int,
    extra_body: dict,
    *,
    temperature: float = 0.0,
    top_p: float | None = None,
) -> dict:
    """One item's reply, graded, with its finish reason and token usage."""
    request = {
        "model": model,
        "messages": [{"role": "user", "content": entry["prompt"]}],
        "temperature": temperature,
        "seed": seed,
        "max_tokens": max_tokens,
        "extra_body": extra_body,
    }
    if top_p is not None:
        request["top_p"] = top_p
    if entry["category"] == "tools":
        request["tools"] = TOOLS
    response = client.chat.completions.create(**request)
    choice = response.choices[0]
    message = choice.message
    calls = []
    for call in message.tool_calls or []:
        try:
            arguments = json.loads(call.function.arguments or "{}")
        except json.JSONDecodeError:
            arguments = {}
        calls.append({"name": call.function.name, "arguments": arguments})
    content = message.content or ""
    usage = response.usage
    return {
        **entry,
        "reply": content,
        "tool_calls": calls,
        "passed": grade(entry, content, calls),
        "finish_reason": choice.finish_reason,
        "prompt_tokens": None if usage is None else usage.prompt_tokens,
        "completion_tokens": None if usage is None else usage.completion_tokens,
    }


def accuracy_by_category(results: list[dict]) -> dict[str, float]:
    categories = sorted({result["category"] for result in results})
    scores = {
        category: sum(r["passed"] for r in results if r["category"] == category)
        / sum(r["category"] == category for r in results)
        for category in categories
    }
    scores["overall"] = sum(r["passed"] for r in results) / len(results)
    return scores


def resolve_max_tokens(max_tokens: int | None, extra_body: dict) -> int:
    """``max_tokens`` when given, else the default for whether ``extra_body`` turns thinking on."""
    if max_tokens is not None:
        return max_tokens
    thinking = (extra_body.get("chat_template_kwargs") or {}).get("enable_thinking") is True
    return THINKING_MAX_TOKENS if thinking else DEFAULT_MAX_TOKENS


def public_suite_command(
    base_url: str, model: str, tasks: str, output: str, max_tokens: int, limit: int | None
) -> list[str]:
    """The lm-evaluation-harness command that scores ``tasks`` on the chat-completions endpoint at temperature 0. The
    endpoint key goes in its environment (``OPENAI_API_KEY``), never on the command line."""
    model_args = f"model={model},base_url={base_url.rstrip('/')}/chat/completions,num_concurrent=8,max_retries=3"
    command = [
        "lm_eval",
        "--model",
        "local-chat-completions",
        "--model_args",
        model_args,
        "--tasks",
        tasks,
        "--apply_chat_template",
        "--gen_kwargs",
        f"temperature=0,max_gen_toks={max_tokens}",
        "--output_path",
        output,
    ]
    return command + (["--limit", str(limit)] if limit else [])


def compare(base_path: str, candidate_path: str, max_drop: float) -> int:
    base = json.loads(Path(base_path).read_text())["accuracy"]
    candidate = json.loads(Path(candidate_path).read_text())["accuracy"]
    regressed = []
    for category in base:
        drop = base[category] - candidate.get(category, 0.0)
        print(  # noqa: T201
            f"{category:12s} base {base[category]:.3f}  candidate {candidate.get(category, 0.0):.3f}  drop {drop:+.3f}"
        )
        if drop > max_drop:
            regressed.append(category)
    if regressed:
        print(f"regression over {max_drop:.3f} in: {', '.join(regressed)}")  # noqa: T201
        return 1
    print(f"no group dropped by more than {max_drop:.3f}")  # noqa: T201
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base_url", default="http://localhost:8000/v1")
    parser.add_argument("--api_key", default="EMPTY")
    parser.add_argument("--model", default=None)
    parser.add_argument("--output", default=None, help="JSON file for the per-item results and the accuracies.")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top_p", type=float, default=None)
    parser.add_argument(
        "--max_tokens",
        type=int,
        default=None,
        help=f"Tokens per reply (default {DEFAULT_MAX_TOKENS}, or {THINKING_MAX_TOKENS} with thinking on).",
    )
    parser.add_argument("--max_workers", type=int, default=8)
    parser.add_argument("--extra_body", default="{}", help="JSON of endpoint options, e.g. chat_template_kwargs.")
    parser.add_argument("--compare", nargs=2, metavar=("BASE", "CANDIDATE"), help="Compare two result files.")
    parser.add_argument("--max_drop", type=float, default=0.05, help="Largest allowed accuracy drop per group.")
    parser.add_argument(
        "--public_suite",
        default=None,
        metavar="TASKS",
        help="Run these lm-evaluation-harness tasks (comma-separated, e.g. gsm8k,ifeval,mmlu_generative) instead.",
    )
    parser.add_argument("--limit", type=int, default=None, help="Items per --public_suite task (default: all).")
    options = parser.parse_args()
    if options.compare:
        sys.exit(compare(*options.compare, options.max_drop))
    if options.model is None or options.output is None:
        raise SystemExit("--model and --output are required unless --compare is given")

    extra_body = json.loads(options.extra_body)
    max_tokens = resolve_max_tokens(options.max_tokens, extra_body)
    if options.public_suite:
        if shutil.which("lm_eval") is None:
            raise SystemExit('--public_suite needs lm-evaluation-harness: pip install "lm_eval[api]"')
        command = public_suite_command(
            options.base_url, options.model, options.public_suite, options.output, max_tokens, options.limit
        )
        environment = {**os.environ, "OPENAI_API_KEY": options.api_key}
        sys.exit(subprocess.run(command, env=environment, check=False).returncode)

    client = OpenAI(base_url=options.base_url, api_key=options.api_key)
    with ThreadPoolExecutor(max_workers=options.max_workers) as pool:
        results = list(
            pool.map(
                lambda entry: ask(
                    client,
                    options.model,
                    entry,
                    options.seed,
                    max_tokens,
                    extra_body,
                    temperature=options.temperature,
                    top_p=options.top_p,
                ),
                ITEMS,
            )
        )
    completion_tokens = [r["completion_tokens"] for r in results if r["completion_tokens"] is not None]
    report = {
        "model": options.model,
        "seed": options.seed,
        "temperature": options.temperature,
        "top_p": options.top_p,
        "max_tokens": max_tokens,
        "extra_body": extra_body,
        "accuracy": accuracy_by_category(results),
        "length_capped_items": sum(r["finish_reason"] == "length" for r in results),
        "mean_completion_tokens": sum(completion_tokens) / len(completion_tokens) if completion_tokens else None,
        "items": results,
    }
    Path(options.output).parent.mkdir(parents=True, exist_ok=True)
    Path(options.output).write_text(json.dumps(report, indent=2), encoding="utf-8")
    for category, score in report["accuracy"].items():
        print(f"{category:12s} {score:.3f}")  # noqa: T201
    print(f"{'length_capped':12s} {report['length_capped_items']} of {len(results)} replies")  # noqa: T201


if __name__ == "__main__":
    main()
