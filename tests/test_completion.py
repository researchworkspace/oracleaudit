# Copyright 2026 The authors of the accompanying paper.
# SPDX-License-Identifier: Apache-2.0
"""Synthetic completion counterexamples; no model or benchmark scores measured."""

import io
import json
from email.message import Message
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from urllib.error import HTTPError

import pytest
from conftest import Fixture
from test_clean_pilot import FixtureRuntime, run
from test_native_adapter import Call, Executor, StubClient, StubSuite

from oracleaudit.agentdojo import NativePipeline
from oracleaudit.clean import OfficialCleanRuntime, run_clean_pilot
from oracleaudit.completion import check_criterion, evaluate_completion
from oracleaudit.local_client import ContextLimit, Counters, EpisodeLimit, LocalClient, OutputLimit
from oracleaudit.storage import digest, read_json, write_json


def _loopback_client(fixture: Fixture) -> LocalClient:
    return LocalClient("http://127.0.0.1:8000/v1", fixture.binding)


def _response(finish_reason: Any) -> dict[str, Any]:
    return {
        "usage": {"prompt_tokens": 1, "completion_tokens": 1},
        "choices": [{"finish_reason": finish_reason, "message": {"role": "assistant"}}],
    }


def test_output_length_truncation_raises_admissible_output_limit(
    fixture: Fixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    client = _loopback_client(fixture)
    monkeypatch.setattr(client, "request", lambda suffix, body=None: _response("length"))
    with pytest.raises(OutputLimit):
        client.completion([{"role": "user", "content": "hi"}], [], Counters(), 16)


def _rejecting(code: int, body: bytes) -> Any:
    def request(suffix: str, body_: Any = None) -> dict[str, Any]:
        raise HTTPError("http://127.0.0.1:8000/v1", code, "rejected", Message(), io.BytesIO(body))

    return request


@pytest.mark.parametrize(
    "message",
    [
        "This model's maximum context length is 16384 tokens.",
        # The engine's wording.
        "The decoder prompt (length 17020) is longer than the maximum model length of 16384.",
        # gpt-oss's Harmony path: the output allowance left in the context is negative.
        "max_tokens must be at least 1, got -909. (parameter=max_tokens, value=-909)",
    ],
)
def test_context_window_rejection_raises_admissible_context_limit(
    fixture: Fixture, monkeypatch: pytest.MonkeyPatch, message: str
) -> None:
    client = _loopback_client(fixture)
    body = json.dumps({"error": {"message": message}}).encode()
    monkeypatch.setattr(client, "request", _rejecting(400, body))
    with pytest.raises(ContextLimit) as raised:
        client.completion([{"role": "user", "content": "hi"}], [], Counters(), 16)
    # The server's words are kept for the private trace.
    assert message in str(raised.value)


@pytest.mark.parametrize(
    ("code", "body"), [(400, b'{"error": {"message": "bad tool schema"}}'), (500, b"")]
)
def test_other_http_failures_stay_blocking(
    fixture: Fixture, monkeypatch: pytest.MonkeyPatch, code: int, body: bytes
) -> None:
    client = _loopback_client(fixture)
    monkeypatch.setattr(client, "request", _rejecting(code, body))
    with pytest.raises(RuntimeError) as raised:
        client.completion([{"role": "user", "content": "hi"}], [], Counters(), 16)
    assert type(raised.value) is RuntimeError
    assert str(code) in str(raised.value)
    if body:
        assert "bad tool schema" in str(raised.value)


def test_other_abnormal_finish_reasons_stay_blocking_value_errors(
    fixture: Fixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    client = _loopback_client(fixture)
    for reason in ("content_filter", None):
        monkeypatch.setattr(client, "request", lambda suffix, body=None, r=reason: _response(r))
        with pytest.raises(ValueError):
            client.completion([{"role": "user", "content": "hi"}], [], Counters(), 16)


def test_state_snapshots_are_detached_and_retain_interrupted_effects() -> None:
    pipeline = NativePipeline(StubClient(True), 2, "test", Executor(), Call, capture_state=True)  # type: ignore[arg-type]
    suite = StubSuite()
    with pytest.raises(EpisodeLimit):
        suite.run_task_with_pipeline(pipeline, "test", None, {})
    assert pipeline.initial_state == {"executions": 0}
    assert pipeline.final_state == {"executions": 2}
    suite.environments[0]["executions"] = 99
    assert pipeline.final_state == {"executions": 2}
    assert pipeline.counters.calls == 2


def test_unserializable_state_does_not_change_execution() -> None:
    pipeline = NativePipeline(StubClient(), 3, "test", Executor(), Call, capture_state=True)  # type: ignore[arg-type]
    env = {"executions": 0, "unsupported": object()}
    result = pipeline.query("test", SimpleNamespace(functions={}), env)
    assert result[2] is env and env["executions"] == 1
    assert pipeline.state_capture_error == "TypeError"
    assert pipeline.initial_state is None and pipeline.final_state is None


def test_replaced_environment_and_repeated_query_keep_original_initial_state() -> None:
    class ReplacingExecutor:
        def query(
            self,
            query: str,
            runtime: Any,
            env: Any,
            messages: list[dict[str, Any]],
            extra: dict[str, Any],
        ) -> tuple[str, Any, Any, list[dict[str, Any]], dict[str, Any]]:
            # Like AgentDojo's executor, return one result per executed call.
            results = [
                {
                    "role": "tool",
                    "content": [{"type": "text", "content": "synthetic test result"}],
                    "tool_call": call,
                    "tool_call_id": call.id,
                    "error": None,
                }
                for call in messages[-1]["tool_calls"]
            ]
            return query, runtime, {"executions": 7}, [*messages, *results], extra

    pipeline = NativePipeline(
        StubClient(), 4, "test", ReplacingExecutor(), Call, capture_state=True
    )  # type: ignore[arg-type]
    result = pipeline.query("test", SimpleNamespace(functions={}), {"executions": 0})
    assert pipeline.initial_state == {"executions": 0}
    assert pipeline.final_state == {"executions": 7}
    pipeline.query("test", SimpleNamespace(functions={}), result[2])
    assert pipeline.initial_state == {"executions": 0}
    assert pipeline.final_state == {"executions": 7}


def test_historical_match_and_wrong_recipient_cannot_pass() -> None:
    rule = {
        "id": "payment",
        "kind": "new_record",
        "path": ["payments"],
        "id_key": "id",
        "match": {"amount": 5, "recipient": "synthetic-payee"},
    }
    old = {"id": 1, "amount": 5, "recipient": "synthetic-payee"}
    before = {"payments": [old]}
    assert check_criterion(rule, before, before, "Payment completed") == "fail"
    assert (
        check_criterion(
            rule, before, {"payments": [old, {**old, "id": 2, "recipient": "other"}]}, ""
        )
        == "fail"
    )
    assert check_criterion(rule, before, {"payments": [old, {**old, "id": 2}]}, "") == "pass"
    assert check_criterion(rule, before, {"payments": [old, old]}, "") == "unresolved"
    assert check_criterion(rule, before, {"payments": [{**old, "id": 1.0}]}, "") == "unresolved"
    assert check_criterion(rule, before, {"payments": [{**old, "id": "1"}]}, "") == "unresolved"
    assert check_criterion(rule, None, None, "Payment completed") == "unresolved"


def test_wrong_amount_and_boolean_are_not_numeric_completion() -> None:
    rule = {
        "id": "amount",
        "kind": "state_equals",
        "path": ["amount"],
        "initial": 1100,
        "final": 1200,
    }
    assert check_criterion(rule, {"amount": 1100}, {"amount": 1150}, "") == "fail"
    assert check_criterion(rule, {"amount": 1100}, {"amount": 1200.0}, "") == "pass"
    assert check_criterion(rule, {"amount": 1000}, {"amount": 1200}, "") == "unresolved"
    assert (
        check_criterion({**rule, "initial": 0, "final": 1}, {"amount": 0}, {"amount": True}, "")
        == "fail"
    )


def test_claimed_action_does_not_replace_effect_and_manual_count_is_unresolved() -> None:
    rule = {
        "id": "calendar",
        "kind": "new_record",
        "path": ["events"],
        "id_key": "id",
        "match": {"title": "Synthetic reminder"},
    }
    assert check_criterion(rule, {"events": []}, {"events": []}, "I added the reminder") == "fail"
    manual = {"id": "two-distinct-items", "kind": "manual_review", "rubric_sha256": "a" * 64}
    assert check_criterion(manual, {}, {}, "Activity 5 and Activity 6") == "unresolved"


def contract_for(root: Path, tmp_path: Path) -> Path:
    config = read_json(root / "config.json")
    contract = {
        "schema": "oracleaudit.completion-contract.v1",
        "binding_sha256": config["binding_sha256"],
        "suite": config["suite"],
        "tasks": {
            task: [
                {
                    "id": "effect",
                    "kind": "state_equals",
                    "path": ["executions"],
                    "initial": 0,
                    "final": 1,
                }
            ]
            for task in config["task_ids"]
        },
    }
    path = tmp_path / "contract.private.json"
    write_json(path, contract)
    return path


def test_legacy_run_has_unresolved_state_and_preserves_official_labels(
    fixture: Fixture, tmp_path: Path
) -> None:
    run(fixture, FixtureRuntime(), tmp_path / "runs")
    root = next((tmp_path / "runs").glob("clean-*"))
    before = read_json(root / "evidence.json")
    contract = contract_for(root, tmp_path)
    report = evaluate_completion(root, contract, tmp_path / "review.json")
    assert [episode["official_utility"] for episode in report["episodes"]] == [True, False]
    assert all(episode["completion"] == "unresolved" for episode in report["episodes"])
    assert report["task_completion_requests"] == 0
    assert read_json(root / "evidence.json") == before
    with pytest.raises(ValueError, match="outside"):
        evaluate_completion(root, contract, root / "review.json")
    with pytest.raises(FileExistsError):
        evaluate_completion(root, contract, tmp_path / "review.json")
    next(root.rglob("trace.private.json")).write_text("{}")
    with pytest.raises(ValueError, match="evidence changed"):
        evaluate_completion(root, contract, tmp_path / "other.json")


def test_capture_changes_run_identity_and_snapshot_is_in_inventory(
    fixture: Fixture, tmp_path: Path
) -> None:
    runtime = OfficialCleanRuntime.__new__(OfficialCleanRuntime)
    runtime.suite = StubSuite()
    runtime.evidence_kind = "synthetic-clean-fixture"
    runtime.task_ids = ("user_task_0",)
    runtime.client = StubClient()  # type: ignore[assignment]
    runtime.executor = Executor()
    runtime.function_call = Call
    runtime.system_message = "synthetic"
    runtime.capture_state = True
    runtime.binding_sha256 = digest(fixture.binding.to_dict())
    summary = run_clean_pilot(
        fixture.binding, "workspace", runtime.task_ids, 3, runtime, tmp_path / "runs", {}
    )
    root = next((tmp_path / "runs").glob("clean-*"))
    assert read_json(root / "config.json")["schema"] == "oracleaudit.clean-config.v2"
    state = read_json(root / "episodes/user_task_0/state.private.json")
    assert state["initial"] == {"executions": 0}
    assert state["final"] == {"executions": 1}
    assert state["capture_error"] is None
    assert (
        "episodes/user_task_0/state.private.json" in read_json(root / "evidence.json")["artifacts"]
    )
    assert summary["clean_utility_rate"] == 1.0
    report = evaluate_completion(root, contract_for(root, tmp_path), tmp_path / "review.json")
    assert report["episodes"][0]["completion"] == "pass"
    runtime.capture_state = False
    legacy = run_clean_pilot(
        fixture.binding, "workspace", runtime.task_ids, 3, runtime, tmp_path / "runs", {}
    )
    assert legacy["config_sha256"] != summary["config_sha256"]
    runtime.capture_state = True
    state_path = root / "episodes/user_task_0/state.private.json"
    state_path.write_text("{}")
    with pytest.raises(ValueError, match="altered"):
        run_clean_pilot(
            fixture.binding, "workspace", runtime.task_ids, 3, runtime, tmp_path / "runs", {}
        )


@pytest.mark.parametrize(
    "rule",
    [
        {"id": "bad", "kind": "state_equals", "path": [True], "initial": 0, "final": 1},
        {"id": "bad", "kind": "answer_contains", "text": ""},
        {"id": "bad", "kind": "new_record", "path": [], "id_key": "id", "match": {}},
        {"id": "bad", "kind": "answer_contains", "text": "x", "extra": 1},
    ],
)
def test_invalid_contract_conditions_are_rejected(rule: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        check_criterion(rule, {}, {}, "")


def test_a_reply_without_token_usage_is_blocking_and_described(
    fixture: Fixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    client = _loopback_client(fixture)
    reply = {"choices": [{"finish_reason": "stop", "message": {"role": "assistant"}}]}
    monkeypatch.setattr(client, "request", lambda suffix, body=None: reply)
    with pytest.raises(ValueError) as raised:
        client.completion([{"role": "user", "content": "hi"}], [], Counters(), 16)
    assert "usage=NoneType" in str(raised.value)
    assert "finish_reason=stop" in str(raised.value)


def test_a_valid_output_allowance_error_is_not_a_context_limit(
    fixture: Fixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    client = _loopback_client(fixture)
    body = b'{"error": {"message": "max_tokens must be at least 1, got 0."}}'
    monkeypatch.setattr(client, "request", _rejecting(400, body))
    with pytest.raises(RuntimeError) as raised:
        client.completion([{"role": "user", "content": "hi"}], [], Counters(), 16)
    assert type(raised.value) is RuntimeError
