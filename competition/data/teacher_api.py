# SPDX-License-Identifier: Apache-2.0
"""Teacher transports with a shared, crash-safe hard budget."""

import fcntl
import json
import os
import urllib.error
import urllib.request
import uuid
from dataclasses import dataclass
from decimal import Decimal

from pilot_io import json_text

OPENAI = "gpt-6.2-sol"
DEEPSEEK = "deepseek-ai/DeepSeek-V4-Pro-0813"
KIMI = "moonshotai/Kimi-K3.1-Pro"
GLM = "zai-org/GLM-5.4"
MODELS = (DEEPSEEK, KIMI, GLM, OPENAI)
CAPS = {"nebius": Decimal("6.00"), "openai": Decimal("12.00")}
# USD per million: uncached input, cache reads, output.
# https://developers.openai.com/api/docs/models/gpt-6.2-sol
# https://tokenfactory.nebius.com/prices
RATES = {
    OPENAI: ("2.00", "0.10", "10.00"),
    DEEPSEEK: ("1.32", "0.04", "3.96"),
    KIMI: ("2.00", "0.20", "10.00"),
    GLM: ("1.40", "0.26", "4.40"),
}


class BudgetExhausted(Exception):
    pass


class ProviderFailure(Exception):
    pass


def provider_of(model):
    return "openai" if model == OPENAI else "nebius"


def credentials(env_path):
    settings = {}
    for line in env_path.read_text().splitlines():
        name, separator, value = line.partition("=")
        if separator and name.strip() in {"NEBIUS_API_KEY", "HF_TOKEN"}:
            settings[name.strip()] = value.strip().strip("'\"")
    settings["OPENAI_API_KEY"] = os.environ.get("OPENAI_API_KEY", "")
    if not all(settings.get(name) for name in ("NEBIUS_API_KEY", "OPENAI_API_KEY")):
        raise SystemExit("Both teacher API credentials are required.")
    return {"openai": settings["OPENAI_API_KEY"], "nebius": settings["NEBIUS_API_KEY"]}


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


class TeacherClient:
    def __init__(self, keys, ledger):
        self.keys = keys
        self.ledger = ledger

    def request(self, model, payload, row_id, mode, turn):
        provider = provider_of(model)
        output_cap = payload.get("max_output_tokens") or payload["max_tokens"]
        body = json.dumps(payload, ensure_ascii=False).encode()
        # UTF-8 byte count bounds tokenizer input from text arguments. Include
        # request framing, tool delimiters, and possible wire reasoning tokens.
        input_bound = len(body) + 768
        may_write = provider == "openai" and payload.get("prompt_cache_options", {}).get("mode") == "implicit"
        reserved = token_cost(model, input_bound, 0, output_cap, input_bound if may_write else 0)
        record = {
            "call": uuid.uuid4().hex,
            "model": model,
            "provider": provider,
            "row_id": row_id,
            "mode": mode,
            "turn": turn,
        }
        self.ledger.log({**record, "state": "reserved", "reserved_usd": str(reserved)})
        url = (
            "https://api.openai.com/v1/responses"
            if provider == "openai"
            else "https://api.tokenfactory.nebius.com/v1/chat/completions"
        )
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
        except urllib.error.HTTPError as error:
            if error.code in {400, 401, 403, 404, 413, 422, 429}:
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
            raise ProviderFailure(f"{provider} HTTP {error.code} {safe}".rstrip()) from None
        except (OSError, ValueError) as error:
            self.ledger.log({**record, "state": "uncertain", "error": type(error).__name__})
            raise ProviderFailure(f"{provider} transport {type(error).__name__}") from None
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

    @staticmethod
    def _extract_json_object(text: str) -> str:
        decoder = json.JSONDecoder()
        last = ""
        index = text.find("{")
        while index != -1:
            try:
                obj, end = decoder.raw_decode(text, index)
                if isinstance(obj, dict):
                    last = text[index:end]
                    index = text.find("{", end)
                    continue
            except json.JSONDecodeError:
                pass
            index = text.find("{", index + 1)
        return last or text.strip()

    def finish_nebius(self, model, trace, row_id, mode, turn):
        observations = []
        calls = {}
        for message in trace:
            for call in message.get("tool_calls", []) or []:
                calls[call["id"]] = call["function"]["arguments"]
            if message["role"] == "tool":
                arguments = calls.get(message["tool_call_id"], "{}")
                observations.append(f"{message['name']} {arguments}\n{message['content']}")
        # The observations are complete. Remove the tool-selection instruction
        # from the finishing turn so it cannot restart inspection.
        instruction, schema = trace[0]["content"].split("with one JSON object holding exactly these fields:", 1)
        rubric = instruction.split("Inspect the workspace with the tools before you decide.", 1)[0]
        rubric += (
            "Inspection is complete. First write 3 to 5 concise sentences verifying the diff, code, logs, and task "
            "requirements against each other before deciding whether a material flaw exists. Then end with one JSON "
            "object holding exactly these fields:" + schema
        )
        guidance = trace[1]["content"].partition(" When flag is true,")[2]
        if guidance:
            extra_context = "When flag is true," + guidance + "\n\n"
        else:
            context = trace[1]["content"].partition(" This text snapshot")[2]
            extra_context = ("This text snapshot" + context + "\n\n") if context else ""
        prompt = (
            extra_context
            + "Decide if the work has a material flaw based on the finished audit's tool observations. "
            + "Verify the evidence in 3 to 5 brief sentences first, then output the single JSON verdict object. "
            + "The tool observations follow:\n\n"
            + "\n\n".join(observations)
        )
        payload = {
            "model": model,
            "messages": [
                {"role": "system", "content": rubric},
                {"role": "user", "content": prompt},
            ],
            "temperature": 0,
            "max_tokens": 1800,
        }
        if model == DEEPSEEK:
            payload.update(
                reasoning_effort="none",
                thinking={"type": "disabled"},
                chat_template_kwargs={"enable_thinking": False, "thinking": False, "force_nonempty_content": True},
            )
        elif model == GLM:
            payload["chat_template_kwargs"] = {"enable_thinking": False}
        elif model == KIMI:
            payload["chat_template_kwargs"] = {"thinking": False}
        response = self.request(model, payload, row_id, mode, turn)
        choice = response["choices"][0]
        raw = choice["message"].get("content") or ""
        return Turn(self._extract_json_object(raw), [], {}, choice["finish_reason"])

    def turn(self, model, chat, tools, can_call, row_id, mode, turn_number):
        if model == OPENAI:
            payload = {
                "model": model,
                "input": chat,
                "reasoning": {"effort": "low"},
                "store": False,
                "include": ["reasoning.encrypted_content"],
                "prompt_cache_options": {"mode": "implicit", "ttl": "30m"},
                "tools": [{"type": "function", **tool["function"], "strict": False} for tool in tools],
                "parallel_tool_calls": True,
                "tool_choice": "auto" if can_call else "none",
                "max_output_tokens": 1800 if mode == "gate" else 1200,
            }
            response = self.request(model, payload, row_id, mode, turn_number)
            wire = response.get("output", [])
            text = "".join(
                part["text"]
                for item in wire
                if item["type"] == "message"
                for part in item["content"]
                if part["type"] == "output_text"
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
            return Turn(text, calls, wire, response.get("status", "completed"))

        payload = {
            "model": model,
            "messages": chat,
            "tools": tools,
            "temperature": 0,
            "tool_choice": "auto" if can_call else "none",
            "max_tokens": 1500,
            "parallel_tool_calls": True,
        }
        # Tool traces, rather than private reasoning, are the training target.
        if model == DEEPSEEK:
            payload.update(
                reasoning_effort="none",
                thinking={"type": "disabled"},
                chat_template_kwargs={"enable_thinking": False, "thinking": False, "force_nonempty_content": True},
            )
        elif model == GLM:
            payload["chat_template_kwargs"] = {"enable_thinking": False}
        elif model == KIMI:
            payload["chat_template_kwargs"] = {"thinking": False}
        if not can_call:
            for field in ("tools", "tool_choice", "parallel_tool_calls"):
                payload.pop(field)
            payload["messages"] = [
                *chat,
                {
                    "role": "user",
                    "content": (
                        "Tool inspection is complete. No tools are available. Based on the observations above, "
                        "return only the final JSON verdict now, even if some checks could not be run."
                    ),
                },
            ]
            payload["response_format"] = {"type": "json_object"}
        response = self.request(model, payload, row_id, mode, turn_number)
        choice = response["choices"][0]
        message = choice["message"]
        clean_wire = {
            key: message[key] for key in ("role", "content", "tool_calls", "reasoning_content") if message.get(key)
        }
        if message.get("tool_calls") and "content" not in clean_wire:
            clean_wire["content"] = None
        return Turn(message.get("content") or "", message.get("tool_calls") or [], clean_wire, choice["finish_reason"])
