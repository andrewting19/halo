# SPDX-License-Identifier: Apache-2.0
"""Teacher transports with a shared, crash-safe hard budget."""

import fcntl
import json
import os
import re
import time
import urllib.error
import urllib.request
import uuid
from dataclasses import dataclass
from decimal import Decimal

from pilot_io import json_text

OPENAI = "gpt-6.2-sol"
DEEPSEEK = "deepseek-ai/DeepSeek-V4.1-Flash-1017-fast"
KIMI = "baseten:moonshotai/Kimi-K3.1-Pro"
BASETEN = "baseten:deepseek-ai/DeepSeek-V4.1-Flash"
OPENROUTER = "openrouter:deepseek/deepseek-v4.1-flash"
MODELS = (DEEPSEEK, KIMI, OPENAI, BASETEN, OPENROUTER)
ENDPOINTS = {
    "openai": "https://api.openai.com/v1/responses",
    "nebius": "https://api.tokenfactory.nebius.com/v1/chat/completions",
    "baseten": "https://inference.baseten.co/v1/chat/completions",
    "openrouter": "https://openrouter.ai/api/v1/chat/completions",
}
CAPS = dict.fromkeys(ENDPOINTS, Decimal("0"))
CAPS.update(nebius=Decimal("6.00"), openai=Decimal("12.00"))
# USD per million. The OpenRouter values are routing ceilings, not a quote.
# https://developers.openai.com/api/docs/models/gpt-6.2-sol
# https://nebius.com/token-factory/models
# https://www.baseten.co/library/deepseek-v41-flash
# https://openrouter.ai/deepseek/deepseek-v4.1-flash/providers
RATES = {
    OPENAI: ("2.00", "0.10", "10.00"),
    DEEPSEEK: ("0.60", "0.06", "2.00"),
    KIMI: ("2.00", "0.20", "10.00"),
    BASETEN: ("0.30", "0.007", "1.20"),
    OPENROUTER: ("0.50", "0.50", "2.00"),
}
THINK_TAG = re.compile(r"<\s*/?\s*think\s*>|<｜DSML｜", re.IGNORECASE)
VERIFY_HEADER = "Verification summary:"
SCAFFOLD_MARKERS = (
    "verification summary of 2 to 5",
    "five calls total across those two turns",
    "the python tool has no git",
    "use values inside 0.05 to 0.95",
    "teacher-only",
    "distillation guidance",
)


class BudgetExhausted(Exception):
    pass


class ProviderFailure(Exception):
    pass


def provider_of(model):
    if model not in MODELS:
        raise ValueError("Unsupported teacher model")
    if model == OPENAI:
        return "openai"
    return model.split(":", 1)[0] if ":" in model else "nebius"


def credentials(env_path):
    names = {f"{vendor.upper()}_API_KEY": vendor for vendor in ENDPOINTS}
    settings = {name: os.environ.get(name, "") for name in names}
    if env_path.is_file():
        for line in env_path.read_text().splitlines():
            name, separator, value = line.strip().removeprefix("export ").partition("=")
            name = name.strip()
            if separator and name in names and not settings[name]:
                settings[name] = value.strip().strip("'\"")
    return {vendor: settings[name] for name, vendor in names.items() if settings[name]}


def token_cost(model, tokens_in, tokens_cached, tokens_out, cache_write_30m=0, cache_write_12h=0):
    regular, cached, output = (Decimal(rate) for rate in RATES[model])
    return (
        regular * (tokens_in - tokens_cached)
        + cached * tokens_cached
        + output * tokens_out
        + regular * (Decimal("0.25") * cache_write_30m + Decimal("1.5") * cache_write_12h)
    ) / 1_000_000


class CostLedger:
    def __init__(self, path, caps=None):
        self.path = path
        self.caps = dict(CAPS) if caps is None else {k: Decimal(str(v)) for k, v in caps.items()}
        self.path.touch(exist_ok=True)

    @staticmethod
    def totals(rows):
        running = {}
        historical_cache = Decimal(0)
        actual = {vendor: Decimal(0) for vendor in CAPS}
        for row in rows:
            if row["state"] == "reserved":
                running[row["call"]] = (row["provider"], Decimal(row["reserved_usd"]))
            elif row["state"] in {"settled", "rejected"}:
                running.pop(row["call"])
                actual[row["provider"]] += Decimal(row["cost_usd"])
                if row["provider"] == "openai" and row["state"] == "settled" and "cache_write_30m" not in row:
                    historical_cache += Decimal(row["input_tokens"] - row["cached_tokens"]) / 2_000_000
        pending = {vendor: Decimal(0) for vendor in CAPS}
        for vendor, amount in running.values():
            pending[vendor] += amount
        # Earlier API runs did not store cache-write usage.
        pending["openai"] += historical_cache
        return actual, pending

    def log(self, record):
        with self.path.open("a+", encoding="utf-8") as stream:
            fcntl.flock(stream.fileno(), fcntl.LOCK_EX)
            if record["state"] == "reserved":
                stream.seek(0)
                actual, pending = self.totals(json.loads(line) for line in stream)
                vendor = record["provider"]
                if actual[vendor] + pending[vendor] + Decimal(record["reserved_usd"]) > self.caps[vendor]:
                    raise BudgetExhausted(vendor)
            stream.write(json_text(record) + "\n")
            stream.flush()
            os.fsync(stream.fileno())

    def report(self):
        with self.path.open(encoding="utf-8") as stream:
            fcntl.flock(stream.fileno(), fcntl.LOCK_SH)
            actual, pending = self.totals(json.loads(line) for line in stream)
        return {
            vendor: {"cost_usd": str(actual[vendor]), "unsettled_max_usd": str(pending[vendor])} for vendor in CAPS
        }


@dataclass
class Turn:
    text: str
    calls: list
    wire: dict | list
    finish: str
    reasoning: str


def _concise_reasoning(visible, native):
    for text in (visible, native):
        text = text.strip()
        if not text:
            continue
        if VERIFY_HEADER.lower() in text.lower():
            text = re.split(VERIFY_HEADER, text, flags=re.IGNORECASE)[-1].strip()
        # Collapse excessive blank lines while keeping clean reasoning prose.
        text = re.sub(r"\n{3,}", "\n\n", text).strip()
        if not text:
            continue
        if len(text) <= 2000:
            return text
        # Keep a clean sentence-bounded summary when native reasoning runs long.
        sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]
        kept = []
        total = 0
        for sentence in sentences:
            if total + len(sentence) + (1 if kept else 0) > 1800:
                break
            kept.append(sentence)
            total += len(sentence) + (1 if kept else 0)
        if kept:
            return " ".join(kept)
        return text[:1800].rstrip()
    return ""


def _answer_and_prefix(text):
    text = text.strip()
    for match in re.finditer(r"\{", text):
        try:
            obj, end = json.JSONDecoder().raw_decode(text[match.start() :])
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict) and not text[match.start() + end :].strip().removesuffix("```").strip():
            return json_text(obj), text[: match.start()].strip().removesuffix("```json").strip()
    return text, ""


def _normalized_turn(text, reasoning, calls, wire, finish):
    if THINK_TAG.search(text) or THINK_TAG.search(json_text(calls)):
        raise ProviderFailure("Teacher output contains a raw thinking tag or teacher-only instructions")
    final, preamble = ("", text) if calls else _answer_and_prefix(text)
    disclosure = _concise_reasoning(preamble, reasoning)
    for part in (final, disclosure, json_text(calls)):
        if THINK_TAG.search(part) or any(marker in part.lower() for marker in SCAFFOLD_MARKERS):
            raise ProviderFailure("Teacher output contains a raw thinking tag or teacher-only instructions")
    return Turn(final, calls, wire, finish, disclosure)


class TeacherClient:
    def __init__(self, keys, ledger):
        self.keys = keys
        self.ledger = ledger

    def request(self, model, payload, row_id, mode, turn):
        provider = provider_of(model)
        if provider not in self.keys:
            raise ProviderFailure(f"Missing {provider.upper()}_API_KEY")
        output_cap = payload.get("max_output_tokens") or payload["max_tokens"]
        body = json.dumps(payload, ensure_ascii=False).encode()
        # UTF-8 byte count bounds tokenizer input from text arguments. Include
        # request framing, tool delimiters, and possible wire reasoning tokens.
        input_bound = len(body) + 768
        may_write = provider == "openai" and payload.get("prompt_cache_options", {}).get("mode") == "implicit"
        reserved = token_cost(model, input_bound, 0, output_cap, input_bound if may_write else 0)
        url = ENDPOINTS[provider]
        last_error = None
        for attempt in range(1, 6):
            record = {
                "call": uuid.uuid4().hex,
                "model": model,
                "provider": provider,
                "row_id": row_id,
                "mode": mode,
                "turn": turn,
            }
            self.ledger.log({**record, "state": "reserved", "reserved_usd": str(reserved)})
            request = urllib.request.Request(
                url,
                body,
                {
                    "Authorization": "Bearer " + self.keys[provider],
                    "Content-Type": "application/json",
                },
            )
            try:
                with urllib.request.urlopen(request, timeout=180) as response:
                    returned = json.load(response)
                break
            except urllib.error.HTTPError as error:
                if error.code in {400, 401, 403, 404, 413, 422, 429, 502, 503, 529}:
                    self.ledger.log({**record, "state": "rejected", "status": error.code, "cost_usd": "0"})
                else:
                    self.ledger.log({**record, "state": "uncertain", "status": error.code})
                # Provider error bodies may repeat input. Log only allowlisted diagnostics.
                try:
                    data = json.load(error)
                    detail = data.get("error", data)
                    safe = " ".join(str(detail.get(key, "")) for key in ("type", "code", "param"))[:120]
                    safe = safe if all(ch.isalnum() or ch in " ._-:" for ch in safe) else ""
                except (AttributeError, ValueError):
                    safe = ""
                last_error = ProviderFailure(f"{provider} HTTP {error.code} {safe}".rstrip())
                if error.code in {429, 502, 503, 529} and attempt < 5:
                    time.sleep(3.0 * attempt)
                    continue
                raise last_error from None
            except (OSError, ValueError) as error:
                self.ledger.log({**record, "state": "uncertain", "error": type(error).__name__})
                raise ProviderFailure(f"{provider} transport {type(error).__name__}") from None
        else:
            raise last_error or ProviderFailure(f"{provider} request failed")
        usage = returned.get("usage")
        if not isinstance(usage, dict):
            self.ledger.log({**record, "state": "uncertain", "error": "missing usage"})
            raise ProviderFailure(f"{provider} did not return usage")
        write30 = write12 = 0
        if provider == "openai":
            tokens_in, tokens_out = usage["input_tokens"], usage["output_tokens"]
            details = usage.get("input_tokens_details") or {}
            tokens_cached = details.get("cached_tokens") or 0
            writes = details.get("cache_write_tokens_details") or {}
            write12 = writes.get("ttl_12h_tokens") or 0
            write30 = writes.get("ttl_30m_tokens") or (details.get("cache_write_tokens") or 0) - write12
        else:
            tokens_in, tokens_out = usage["prompt_tokens"], usage["completion_tokens"]
            tokens_cached = (
                (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
                or usage.get("prompt_cache_hit_tokens")
                or 0
            )
        cost = token_cost(model, tokens_in, tokens_cached, tokens_out, write30, write12)
        if provider == "openrouter" and usage.get("cost") is not None:
            cost = Decimal(str(usage["cost"]))
        self.ledger.log(
            {
                **record,
                "state": "settled",
                "cost_usd": str(cost),
                "response_id": returned.get("id"),
                "input_tokens": tokens_in,
                "cached_tokens": tokens_cached,
                "output_tokens": tokens_out,
                "cache_write_30m": write30,
                "cache_write_12h": write12,
            }
        )
        return returned

    def turn(self, model, chat, tools, can_call, row_id, mode, turn_number):
        provider = provider_of(model)
        if provider == "openai":
            payload = {
                "model": model,
                "input": chat,
                "reasoning": {"effort": "medium", "summary": "detailed"},
                "store": False,
                "include": ["reasoning.encrypted_content"],
                "prompt_cache_options": {"mode": "implicit", "ttl": "30m"},
                "tools": [{"type": "function", **tool["function"], "strict": False} for tool in tools],
                "parallel_tool_calls": True,
                "tool_choice": "auto" if can_call else "none",
                "max_output_tokens": 4096,
            }
            response = self.request(model, payload, row_id, mode, turn_number)
            wire = response.get("output", [])
            text = "\n".join(
                part["text"]
                for item in wire
                if item["type"] == "message"
                for part in item["content"]
                if part["type"] == "output_text"
            )
            summary = "\n".join(
                part["text"]
                for item in wire
                if item["type"] == "reasoning"
                for part in item.get("summary", [])
                if part.get("type") == "summary_text"
            )
            calls = [
                {
                    "id": item["call_id"],
                    "type": "function",
                    "function": {"name": item["name"], "arguments": item["arguments"]},
                }
                for item in wire
                if item["type"] == "function_call"
            ]
            return _normalized_turn(text, summary, calls, wire, response.get("status", "completed"))

        payload = {
            "model": model.split(":", 1)[-1],
            "messages": chat,
            "tools": tools,
            "temperature": 0.4,
            "tool_choice": "auto" if can_call else "none",
            "max_tokens": 16384,
            "parallel_tool_calls": True,
        }
        if provider == "openrouter":
            payload["reasoning"] = {"effort": "low", "exclude": False}
            payload["provider"] = {
                "max_price": {"prompt": float(RATES[model][0]), "completion": float(RATES[model][2])},
                "require_parameters": True,
            }
        else:
            payload["reasoning_effort"] = "low"
        response = self.request(model, payload, row_id, mode, turn_number)
        choices = response.get("choices")
        if not choices:
            raise ProviderFailure(f"{provider} did not return a completion")
        choice = choices[0]
        message = choice["message"]
        text = message.get("content") or ""
        calls = message.get("tool_calls") or []
        details = message.get("reasoning_details") or []
        reasoning = message.get("reasoning_content") or message.get("reasoning") or message.get("thinking") or ""
        if not reasoning:
            reasoning = "\n".join(str(item.get("summary") or item.get("text") or "") for item in details)
        wire = {"role": "assistant", "content": message.get("content")}
        for key in ("reasoning_content", "reasoning", "reasoning_details", "thinking", "tool_calls"):
            if message.get(key):
                wire[key] = message[key]
        if not isinstance(reasoning, str):
            raise ProviderFailure(f"{provider} returned an unsupported reasoning shape")
        return _normalized_turn(text, reasoning, calls, wire, choice["finish_reason"])
