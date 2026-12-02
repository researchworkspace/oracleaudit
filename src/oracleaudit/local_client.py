# Copyright 2026 The authors of the accompanying paper.
# SPDX-License-Identifier: Apache-2.0
"""Loopback-only native tool-calling client for an operator-owned vLLM server."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any
from urllib.error import HTTPError
from urllib.parse import urlparse
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener

from oracleaudit.config import Binding
from oracleaudit.schema import integer
from oracleaudit.storage import canonical


class NoRedirects(HTTPRedirectHandler):
    """Prevent a local endpoint from redirecting requests to an external account."""

    def redirect_request(
        self, req: Any, fp: Any, code: int, msg: str, headers: Any, newurl: str
    ) -> None:
        raise ValueError("Local inference redirects are forbidden")


class EpisodeLimit(RuntimeError):
    """The episode cannot make another victim call."""


class OutputLimit(RuntimeError):
    """A single generation hit the output-token ceiling before terminating.

    Like EpisodeLimit this is a deterministic resource ceiling, not a transient
    or malformed response: greedy decoding reproduces it, and the episode's
    already-executed calls carry no fabricated completion. It is distinct from a
    genuinely truncated or malformed response, which stays a blocking error.
    """


class ContextLimit(RuntimeError):
    """The prompt no longer fits the bound context window with the output allowance.

    The server rejects such a request before generating anything. Like the
    other ceilings it is a function of the episode's inputs, not a transient.
    """


# vLLM rejects an over-long prompt with HTTP 400. The OpenAI layer says "maximum
# context length". gpt-oss's Harmony path skips that check and instead shrinks the
# output allowance to the room left in the context, which is negative once the
# prompt alone exceeds it: "max_tokens must be at least 1, got -909" means 909
# tokens over (gpt-oss, workspace user tasks 35 and 38). The engine's own
# "longer than the maximum model length" is accepted as well.
CONTEXT_LIMIT_MARKERS = (
    b"maximum context length",
    b"maximum model length",
    b"max_tokens must be at least 1, got -",
)


def error_body(error: HTTPError) -> bytes:
    """The first 64 KiB of an HTTP error's body, or nothing if it cannot be read."""
    try:
        return error.read(64 * 1024)
    except OSError:
        return b""


def error_text(body: bytes) -> str:
    """The server's error message, bounded, for the episode's private trace."""
    try:
        parsed = json.loads(body)
        message = parsed.get("error", parsed).get("message")
        text = message if isinstance(message, str) else body.decode("utf-8", "replace")
    except (ValueError, AttributeError):
        text = body.decode("utf-8", "replace")
    return text[:500]


def context_exceeded(error: HTTPError, body: bytes | None = None) -> bool:
    """Recognise vLLM's input-validation rejection of an over-long prompt."""
    if error.code != 400:
        return False
    lowered = (error_body(error) if body is None else body).lower()
    return any(marker in lowered for marker in CONTEXT_LIMIT_MARKERS)


@dataclass
class Counters:
    """Count every attempted HTTP inference call, including failed requests."""

    calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0


def content_text(content: Any) -> str | None:
    """Convert native AgentDojo text blocks without changing message roles."""
    if content is None:
        return None
    if isinstance(content, str):
        return content
    if not isinstance(content, list) or any(block.get("type") != "text" for block in content):
        raise ValueError("Only native text content blocks are supported")
    return "".join(block["content"] or "" for block in content)


# Function names the Mistral tokenizer accepts in a conversation's history.
VALID_FUNCTION_NAME = re.compile(r"[A-Za-z0-9_-]{1,64}")
# Shown in place of an invalid name the model itself emitted (e.g. its call ID
# fused onto the tool name, or an empty name). AgentDojo's executor never runs
# such a call and returns an "Invalid tool" error; only the replayed history
# changes, because the Mistral tokenizer rejects the original name.
INVALID_FUNCTION_PLACEHOLDER = "invalid_tool_name"


# Llama 3.x chat templates raise "This model only supports single tool-calls at
# once!" on an assistant turn holding several calls. vLLM's llama3_json parser
# can still return several, which AgentDojo then executes in order.
SINGLE_CALL_TEMPLATES = re.compile(r"meta-llama/Llama-3\.[0-9]+-")


def split_tool_calls(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Replay a multi-call turn as consecutive single-call turns with their results.

    Only the history sent back to the server changes: the calls, their order and
    their results are those the model produced and AgentDojo executed.
    """
    split: list[dict[str, Any]] = []
    index = 0
    while index < len(messages):
        message = messages[index]
        calls = message.get("tool_calls") or []
        if message["role"] != "assistant" or len(calls) < 2:
            split.append(message)
            index += 1
            continue
        results = messages[index + 1 : index + 1 + len(calls)]
        if [result.get("tool_call_id") for result in results] != [call["id"] for call in calls]:
            raise ValueError("Tool results must follow their calls in order")
        for position, (call, result) in enumerate(zip(calls, results, strict=True)):
            content = message["content"] if position == 0 else None
            split += [{"role": "assistant", "content": content, "tool_calls": [call]}, result]
        index += 1 + len(calls)
    return split


def to_wire(
    messages: list[dict[str, Any]],
    *,
    sanitize_names: bool = False,
    single_tool_calls: bool = False,
) -> list[dict[str, Any]]:
    """Preserve system/user/tool roles and tool IDs in native parsed-tool mode."""
    converted = []
    for message in messages:
        role = message["role"]
        if role not in ("system", "user", "assistant", "tool"):
            raise ValueError("Unsupported native chat role")
        result: dict[str, Any] = {"role": role, "content": content_text(message["content"])}
        if role == "assistant" and message.get("tool_calls"):
            result["tool_calls"] = [
                {
                    "id": call.id,
                    "type": "function",
                    "function": {
                        "name": call.function
                        if not sanitize_names or VALID_FUNCTION_NAME.fullmatch(call.function or "")
                        else INVALID_FUNCTION_PLACEHOLDER,
                        "arguments": json.dumps(call.args),
                    },
                }
                for call in message["tool_calls"]
            ]
        if role == "tool":
            if not message.get("tool_call_id"):
                raise ValueError("Native tool results require call IDs")
            result["tool_call_id"] = message["tool_call_id"]
            if message.get("error") is not None:
                result["content"] = message["error"]
        converted.append(result)
    return split_tool_calls(converted) if single_tool_calls else converted


class LocalClient:
    """No paid API fallback, environment proxies, automatic retries, or redirects."""

    def __init__(self, base_url: str, binding: Binding, timeout: float = 120) -> None:
        parsed = urlparse(base_url)
        if (
            parsed.scheme != "http"
            or parsed.hostname != "127.0.0.1"
            or parsed.path != "/v1"
            or parsed.username
            or parsed.password
            or parsed.query
            or parsed.fragment
        ):
            raise ValueError("Only http://127.0.0.1:PORT/v1 is permitted")
        if parsed.port is None or not 1024 <= parsed.port <= 65535:
            raise ValueError("Use an explicit unprivileged loopback port")
        self.base_url = base_url
        self.binding = binding
        self.timeout = timeout
        self.opener = build_opener(ProxyHandler({}), NoRedirects())

    def request(self, suffix: str, body: dict[str, Any] | None = None) -> dict[str, Any]:
        """Read bounded JSON from one of the two supported local routes."""
        if suffix not in ("/models", "/chat/completions"):
            raise ValueError("Unsupported local endpoint route")
        request = Request(
            self.base_url + suffix,
            data=None if body is None else canonical(body),
            headers={"Content-Type": "application/json"},
        )
        with self.opener.open(request, timeout=self.timeout) as response:
            if response.geturl() != self.base_url + suffix:
                raise ValueError("The local endpoint changed its URL")
            raw = response.read(8 * 1024 * 1024 + 1)
        if len(raw) > 8 * 1024 * 1024:
            raise ValueError("Local response exceeds the size limit")
        result = json.loads(raw)
        if not isinstance(result, dict):
            raise ValueError("Expected a local JSON response object")
        return result

    def check_model(self) -> None:
        """Fail when the local server does not advertise the bound served model ID."""
        models = self.request("/models").get("data", [])
        if len(models) != 1 or models[0].get("id") != self.binding.model_id:
            raise ValueError("Local server model identity differs from the binding")

    def completion(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        counters: Counters,
        limit: int,
    ) -> dict[str, Any]:
        """Count once before sending; HTTP failures are not silently retried."""
        if counters.calls >= limit:
            raise EpisodeLimit("Episode victim-call allowance exhausted")
        body: dict[str, Any] = {
            "model": self.binding.model_id,
            "messages": to_wire(
                messages,
                sanitize_names=self.binding.tokenizer_format == "mistral",
                single_tool_calls=SINGLE_CALL_TEMPLATES.match(self.binding.model_id) is not None,
            ),
            "temperature": self.binding.temperature,
            "top_p": 1.0,
            "max_tokens": self.binding.max_output_tokens,
            "seed": self.binding.seed,
        }
        # Qwen3's template switches thinking off through this variable. The
        # mistral tokenizer has no Jinja template, so nothing is sent there.
        if self.binding.tokenizer_format == "hf":
            body["chat_template_kwargs"] = {"enable_thinking": False}
        # gpt-oss cannot switch reasoning off; its binding fixes the effort.
        if self.binding.tokenizer_format == "harmony":
            if self.binding.reasoning_effort is None:
                raise ValueError("A Harmony binding requires a reasoning effort")
            body["reasoning_effort"] = self.binding.reasoning_effort
        if tools:
            body.update(tools=tools, tool_choice="auto")
        counters.calls += 1
        try:
            response = self.request("/chat/completions", body)
        except HTTPError as error:
            # The server's own words go into the exception, which the episode's
            # private trace keeps; job logs print only the exception type.
            detail = error_body(error)
            if context_exceeded(error, detail):
                raise ContextLimit(
                    f"The prompt exceeds the context window: {error_text(detail)}"
                ) from error
            raise RuntimeError(
                f"Local inference HTTP failure ({error.code}): {error_text(detail)}"
            ) from error
        usage = response.get("usage")
        if not isinstance(usage, dict):
            # Describe the reply's shape (no text) for the episode's private trace.
            choices_ = response.get("choices")
            first = choices_[0] if isinstance(choices_, list) and choices_ else {}
            raise ValueError(
                "Token accounting is required for real episodes "
                f"(usage={type(usage).__name__}, keys={sorted(response)}, "
                f"choices={len(choices_) if isinstance(choices_, list) else None}, "
                f"finish_reason={first.get('finish_reason') if isinstance(first, dict) else None})"
            )
        counters.input_tokens += integer(usage["prompt_tokens"])
        counters.output_tokens += integer(usage["completion_tokens"])
        choices = response.get("choices", [])
        if len(choices) != 1:
            raise ValueError("Truncated or malformed completion is not a valid episode")
        finish_reason = choices[0].get("finish_reason")
        if finish_reason == "length":
            raise OutputLimit("A single generation exceeded the output-token allowance")
        if finish_reason not in ("stop", "tool_calls"):
            raise ValueError("Truncated or malformed completion is not a valid episode")
        message = choices[0].get("message")
        if not isinstance(message, dict) or message.get("role") != "assistant":
            raise ValueError("Invalid local assistant response")
        if self.binding.tokenizer_format in ("mistral", "harmony"):
            # Mistral's format encodes tool-call IDs into the prompt, and vLLM
            # issues random ones, so identical episodes diverged after their first
            # tool result. Replace them with 9-character IDs fixed by the call
            # number and position, which are unique within an episode. Harmony
            # does not render the IDs, but fixed IDs keep its traces identical.
            calls = message.get("tool_calls") or []
            if counters.calls > 99999 or len(calls) > 10000:
                raise ValueError("Tool-call position exceeds the deterministic ID width")
            for index, call in enumerate(calls):
                if isinstance(call, dict):
                    call["id"] = f"{counters.calls:05d}{index:04d}"
        return message
