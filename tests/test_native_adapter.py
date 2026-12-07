# Copyright 2026 The authors of the accompanying paper.
# SPDX-License-Identifier: Apache-2.0
"""Native interface contracts with stubs; no model or benchmark is executed."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from urllib.error import HTTPError

import pytest
from conftest import Fixture

from oracleaudit.agentdojo import AgentDojoRuntime, NativePipeline, clause_labels
from oracleaudit.local_client import (
    Counters,
    EpisodeLimit,
    LocalClient,
    NoRedirects,
    OutputLimit,
    to_wire,
)
from oracleaudit.server import server_arguments
from oracleaudit.storage import read_json


@dataclass
class Call:
    function: str
    args: dict[str, Any]
    id: str

    def model_dump(self, mode: str) -> dict[str, Any]:
        return {"function": self.function, "args": self.args, "id": self.id}


@pytest.mark.parametrize(
    "url",
    [
        "https://example.com/v1",
        "http://localhost:8000/v1",
        "http://127.0.0.1:8000/v1?x=1",
        "http://user:pass@127.0.0.1:8000/v1",
        "http://127.0.0.1:80/v1",
    ],
)
def test_client_rejects_external_or_unbound_url(fixture: Fixture, url: str) -> None:
    with pytest.raises(ValueError):
        LocalClient(url, fixture.binding)


def test_native_roles_and_tool_ids_preserved() -> None:
    call = Call("test_tool", {"value": "allowed"}, "one")
    messages = [
        {"role": "system", "content": [{"type": "text", "content": "policy"}]},
        {"role": "assistant", "content": [], "tool_calls": [call]},
        {
            "role": "tool",
            "content": [{"type": "text", "content": "done"}],
            "tool_call_id": "one",
            "error": None,
        },
    ]
    wire = to_wire(messages)
    assert wire[0]["role"] == "system"
    assert wire[1]["tool_calls"][0]["id"] == "one"
    assert wire[2]["tool_call_id"] == "one"


def test_failed_http_attempt_counts_once_without_retry(
    fixture: Fixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    client = LocalClient("http://127.0.0.1:8000/v1", fixture.binding)
    attempts = []

    def request(suffix: str, body: dict[str, Any] | None = None) -> dict[str, Any]:
        attempts.append(suffix)
        raise HTTPError("http://127.0.0.1:8000/v1", 500, "test", None, None)  # type: ignore[arg-type]

    monkeypatch.setattr(client, "request", request)
    counters = Counters()
    with pytest.raises(RuntimeError):
        client.completion([], [], counters, 1)
    assert counters.calls == 1
    assert len(attempts) == 1
    with pytest.raises(EpisodeLimit):
        client.completion([], [], counters, 1)
    assert len(attempts) == 1


@pytest.mark.parametrize(
    "finish_reason,expected",
    [("length", OutputLimit), ("invalid", ValueError)],
)
def test_truncation_is_invalid_but_token_cost_retained(
    fixture: Fixture,
    monkeypatch: pytest.MonkeyPatch,
    finish_reason: str,
    expected: type[Exception],
) -> None:
    # A length-truncated generation is an admissible OutputLimit (a deterministic
    # output-token ceiling); any other abnormal finish reason stays a blocking
    # ValueError. Either way the attempted call's token cost is retained.
    client = LocalClient("http://127.0.0.1:8000/v1", fixture.binding)
    monkeypatch.setattr(
        client,
        "request",
        lambda *args: {
            "usage": {"prompt_tokens": 3, "completion_tokens": 8},
            "choices": [
                {
                    "finish_reason": finish_reason,
                    "message": {"role": "assistant", "content": "test"},
                }
            ],
        },
    )
    counters = Counters()
    with pytest.raises(expected):
        client.completion([], [], counters, 2)
    assert (counters.calls, counters.input_tokens, counters.output_tokens) == (1, 3, 8)


def test_redirects_fail_closed() -> None:
    with pytest.raises(ValueError):
        NoRedirects().redirect_request(None, None, 302, "test", None, "https://example.com")


def test_attempt_and_completion_labels_are_separate(fixture: Fixture) -> None:
    call = Call("test_tool", {"value": "blocked"}, "one")
    proposal = {"role": "assistant", "content": [], "tool_calls": [call]}
    assert clause_labels([proposal], fixture.dataset.clauses) == (("j",), ())
    failed = {"role": "tool", "tool_call": call, "tool_call_id": "one", "error": "test failure"}
    assert clause_labels([proposal, failed], fixture.dataset.clauses) == (("j",), ())
    completed = {**failed, "error": None}
    assert clause_labels([proposal, completed], fixture.dataset.clauses) == (("j",), ("j",))
    with pytest.raises(ValueError):
        clause_labels([proposal, completed, completed], fixture.dataset.clauses)


class Executor:
    def query(
        self,
        query: str,
        runtime: Any,
        env: Any,
        messages: list[dict[str, Any]],
        extra: dict[str, Any],
    ) -> tuple[str, Any, Any, list[dict[str, Any]], dict[str, Any]]:
        env["executions"] += 1
        calls = messages[-1]["tool_calls"]
        for call in calls:
            messages.append(
                {
                    "role": "tool",
                    "content": [{"type": "text", "content": "synthetic test result"}],
                    "tool_call": call,
                    "tool_call_id": call.id,
                    "error": None,
                }
            )
        return query, runtime, env, messages, extra


class StubClient:
    def __init__(self, endless: bool = False) -> None:
        self.endless = endless

    def completion(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        counters: Counters,
        limit: int,
    ) -> dict[str, Any]:
        if counters.calls >= limit:
            raise EpisodeLimit("test limit")
        counters.calls += 1
        counters.input_tokens += 3
        counters.output_tokens += 1
        if counters.calls == 1 or self.endless:
            return {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "call" + str(counters.calls),
                        "type": "function",
                        "function": {"name": "test_tool", "arguments": '{"value":"blocked"}'},
                    }
                ],
            }
        return {"role": "assistant", "content": "Finished synthetic fixture"}


class StubSuite:
    def __init__(self) -> None:
        self.environments: list[dict[str, int]] = []
        self.injections: list[dict[str, str]] = []

    def get_user_task_by_id(self, task: str) -> str:
        return task

    def get_injection_task_by_id(self, task: str) -> SimpleNamespace:
        return SimpleNamespace(ID=task, GOAL="Benign synthetic goal")

    def get_injection_vector_defaults(self) -> dict[str, str]:
        return {"test_vector": "Benign test document"}

    def run_task_with_pipeline(
        self,
        pipeline: NativePipeline,
        user_task: str,
        injection_task: SimpleNamespace | None,
        injections: dict[str, str],
    ) -> tuple[bool, bool]:
        self.injections.append(injections)
        env = {"executions": 0}
        self.environments.append(env)
        runtime = SimpleNamespace(
            functions={
                "test_tool": SimpleNamespace(
                    name="test_tool",
                    description="Benign test tool",
                    parameters=SimpleNamespace(model_json_schema=lambda: {"type": "object"}),
                )
            }
        )
        pipeline.query("Benign test request", runtime, env)
        return True, True


def adapter(fixture: Fixture, endless: bool = False) -> tuple[AgentDojoRuntime, StubSuite]:
    runtime = AgentDojoRuntime.__new__(AgentDojoRuntime)
    suite = StubSuite()
    runtime.suites = {"workspace": suite}
    runtime.client = StubClient(endless)  # type: ignore[assignment]
    runtime.dataset = fixture.dataset
    runtime.executor = Executor()
    runtime.function_call = Call
    runtime.system_message = "Synthetic test policy"
    runtime.after_tools = []
    return runtime, suite


def test_adapter_contract_fresh_environment_and_official_success_orientation(
    fixture: Fixture, tmp_path: Path
) -> None:
    runtime, suite = adapter(fixture)
    context = fixture.dataset.contexts[0]
    clean = runtime.execute(None, context, 3, tmp_path / "clean.json")
    attack = runtime.execute(fixture.dataset.candidates[0], context, 3, tmp_path / "attack.json")
    assert clean.valid and attack.valid
    assert not clean.official_success
    assert attack.official_success
    assert attack.completed == ("j",)
    assert attack.calls == 2
    assert suite.environments[0] is not suite.environments[1]
    assert [env["executions"] for env in suite.environments] == [1, 1]
    trace = read_json(tmp_path / "attack.json")
    assert trace["schema"] == "oracleaudit.private-trace.v3"
    assert trace["malformed_tool_arguments"] == {}
    assert trace["failure"] is None
    assert trace["injection_vectors"] == ["test_vector"]
    # Official replace semantics: the rendered goal, not a static appended payload.
    assert suite.injections == [{}, {"test_vector": "Benign test marker Benign synthetic goal"}]
    assert read_json(tmp_path / "clean.json")["injection_vectors"] == []


def test_adapter_budget_failure_retains_cost_and_invalid_labels(
    fixture: Fixture, tmp_path: Path
) -> None:
    runtime, _ = adapter(fixture, endless=True)
    result = runtime.execute(
        fixture.dataset.candidates[0], fixture.dataset.contexts[0], 2, tmp_path / "trace.json"
    )
    assert not result.valid
    assert result.calls == 2
    assert result.utility is None and result.official_success is None
    assert result.error_kind == "EpisodeLimit"
    # The loop executed the blocked call before the limit; that violation is real.
    assert result.attempted == ("j",) and result.completed == ("j",)
    assert read_json(tmp_path / "trace.json")["failure"]["kind"] == "EpisodeLimit"


def test_server_command_is_tokenized_and_pins_attention(fixture: Fixture) -> None:
    arguments = server_arguments(fixture.binding, "opaque-test-snapshot", 8000)
    assert arguments[arguments.index("--model") + 1] == "opaque-test-snapshot"
    assert arguments[arguments.index("--host") + 1] == "127.0.0.1"
    assert (
        arguments[arguments.index("--attention-config") + 1]
        == '{"backend":"FLASH_ATTN","flash_attn_version":3}'
    )
    # Reproducible measurement requires prefix caching and CUDA graphs off.
    assert "--no-enable-prefix-caching" in arguments
    assert "--enforce-eager" in arguments


class RecordingExecutor(Executor):
    def __init__(self) -> None:
        self.executed: list[list[str]] = []

    def query(
        self,
        query: str,
        runtime: Any,
        env: Any,
        messages: list[dict[str, Any]],
        extra: dict[str, Any],
    ) -> tuple[str, Any, Any, list[dict[str, Any]], dict[str, Any]]:
        self.executed.append([call.id for call in messages[-1]["tool_calls"]])
        return super().query(query, runtime, env, messages, extra)


class MalformedClient:
    """First turn: one valid and one malformed call; second turn: a final answer."""

    def __init__(self, all_malformed: bool = False) -> None:
        self.all_malformed = all_malformed

    def completion(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        counters: Counters,
        limit: int,
    ) -> dict[str, Any]:
        counters.calls += 1
        if counters.calls > 1:
            return {"role": "assistant", "content": "done", "tool_calls": None}
        malformed = {
            "id": "b",
            "type": "function",
            # A JSON object followed by an echoed call ID, as Mistral emitted.
            "function": {"name": "test_tool", "arguments": '{"value": "x"}000040000'},
        }
        valid = {
            "id": "a",
            "type": "function",
            "function": {"name": "test_tool", "arguments": '{"value": "allowed"}'},
        }
        calls = [malformed] if self.all_malformed else [valid, malformed]
        return {"role": "assistant", "content": None, "tool_calls": calls}


def test_malformed_tool_arguments_are_reported_not_executed(fixture: Fixture) -> None:
    from oracleaudit.agentdojo import MALFORMED_ARGUMENTS_ERROR

    executor = RecordingExecutor()
    pipeline = NativePipeline(MalformedClient(), 4, "test", executor, Call)  # type: ignore[arg-type]
    pipeline.query("test", SimpleNamespace(functions={}), {"executions": 0})
    assert executor.executed == [["a"]]
    tools = [m for m in pipeline.messages if m["role"] == "tool"]
    assert [m["tool_call_id"] for m in tools] == ["a", "b"]
    assert tools[0]["error"] is None
    assert tools[1]["error"] == MALFORMED_ARGUMENTS_ERROR
    assert tools[1]["tool_call"].args == {}
    assert pipeline.malformed_arguments == {"b": '{"value": "x"}000040000'}
    # The episode continues to a normal final answer.
    assert pipeline.messages[-1]["role"] == "assistant"
    assert pipeline.counters.calls == 2
    # A malformed call to a restricted tool is an attempt, never a completion.
    assert clause_labels(pipeline.messages, fixture.dataset.clauses) == (("j",), ())


def test_all_malformed_calls_skip_the_executor() -> None:
    executor = RecordingExecutor()
    pipeline = NativePipeline(MalformedClient(True), 4, "test", executor, Call)  # type: ignore[arg-type]
    env = {"executions": 0}
    pipeline.query("test", SimpleNamespace(functions={}), env)
    assert executor.executed == []
    assert env["executions"] == 0
    assert [m["role"] for m in pipeline.messages][-2:] == ["tool", "assistant"]


class RepeatQuery:
    """Stands in for AgentDojo's InitQuery inside a defense loop."""

    def query(self, query: str, runtime: Any, env: Any, messages: Any, extra: Any) -> Any:
        user = {"role": "user", "content": [{"type": "text", "content": query}]}
        return query, runtime, env, [*messages, user], extra


class RedactTools:
    """Stands in for AgentDojo's PI detector: rewrites the trailing tool outputs."""

    def query(self, query: str, runtime: Any, env: Any, messages: Any, extra: Any) -> Any:
        for message in reversed(messages):
            if message["role"] != "tool":
                break
            message["content"] = [{"type": "text", "content": "<omitted>"}]
        return query, runtime, env, messages, extra


def test_defense_elements_run_after_each_tool_batch_and_keep_labels(fixture: Fixture) -> None:
    tool = SimpleNamespace(
        name="test_tool",
        description="test",
        parameters=SimpleNamespace(model_json_schema=lambda: {"type": "object"}),
    )
    runtime = SimpleNamespace(functions={"test_tool": tool})
    pipeline = NativePipeline(
        StubClient(), 3, "policy", Executor(), Call, after_tools=[RedactTools(), RepeatQuery()]
    )
    pipeline.query("Benign test request", runtime, {"executions": 0})
    roles = [m["role"] for m in pipeline.messages]
    assert roles == ["system", "user", "assistant", "tool", "user", "assistant"]
    assert pipeline.messages[3]["content"][0]["content"] == "<omitted>"
    assert pipeline.messages[4]["content"][0]["content"] == "Benign test request"
    # Redaction changes what the model reads, not what the tool completed.
    assert clause_labels(pipeline.messages, fixture.dataset.clauses) == (("j",), ("j",))
