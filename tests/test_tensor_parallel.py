# Copyright 2026 The authors of the accompanying paper.
# SPDX-License-Identifier: Apache-2.0
"""Tensor-parallel bindings and Llama 3 single-call history; synthetic fixtures only."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from conftest import Fixture

from oracleaudit import bindings, preflight
from oracleaudit.config import AGENTDOJO_COMMIT, Binding
from oracleaudit.local_client import Counters, LocalClient, split_tool_calls, to_wire
from oracleaudit.server import server_arguments
from oracleaudit.storage import read_json, write_json


def test_existing_bindings_keep_their_bytes_and_one_gpu(fixture: Fixture) -> None:
    stored = read_json(fixture.binding_path)
    assert "tensor_parallel_size" not in stored
    assert fixture.binding.tensor_parallel_size == 1
    assert fixture.binding.to_dict() == stored


@pytest.mark.parametrize("size", [2, 4])
def test_tensor_parallel_size_round_trips(fixture: Fixture, size: int) -> None:
    raw = {**fixture.binding.to_dict(), "tensor_parallel_size": size}
    binding = Binding.parse(raw, "matrix-replay")
    assert binding.tensor_parallel_size == size
    assert binding.to_dict() == raw


@pytest.mark.parametrize("size", [0, 3, 8, True, 2.0])
def test_unsupported_tensor_parallel_sizes_are_rejected(fixture: Fixture, size: Any) -> None:
    with pytest.raises(ValueError):
        Binding.parse({**fixture.binding.to_dict(), "tensor_parallel_size": size}, "matrix-replay")


def test_server_shards_only_multi_gpu_bindings(fixture: Fixture) -> None:
    single = server_arguments(fixture.binding, "opaque-test-snapshot", 8000)
    assert "--tensor-parallel-size" not in single
    sharded = server_arguments(
        replace(fixture.binding, tensor_parallel_size=4), "opaque-test-snapshot", 8000
    )
    assert sharded[sharded.index("--tensor-parallel-size") + 1] == "4"
    assert sharded[: len(single)] == single


def _stub_capture(monkeypatch: pytest.MonkeyPatch, snapshot: Path) -> None:
    monkeypatch.setenv("ORACLEAUDIT_MODEL_PATH", str(snapshot))
    monkeypatch.setattr(
        bindings.subprocess,
        "run",
        lambda args, **kwargs: SimpleNamespace(stdout="a" * 40 if args[-1] == "HEAD" else ""),
    )
    monkeypatch.setattr(bindings.metadata, "version", lambda name: "1.0.0")
    monkeypatch.setattr(
        bindings.metadata,
        "distribution",
        lambda name: SimpleNamespace(
            read_text=lambda filename: json.dumps({"vcs_info": {"commit_id": AGENTDOJO_COMMIT}})
        ),
    )


def test_capture_records_tensor_parallel_size_only_when_sharded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    snapshot = tmp_path / ("b" * 40)
    write_json(snapshot / "config.json", {})
    write_json(snapshot / "tokenizer_config.json", {"chat_template": "synthetic"})
    _stub_capture(monkeypatch, snapshot)
    single = bindings.capture_binding(tmp_path, "test/model", "v1.0.0", "hermes", 4096, 128)
    assert "tensor_parallel_size" not in single.to_dict()
    sharded = bindings.capture_binding(
        tmp_path, "test/model", "v1.0.0", "llama3_json", 4096, 128, tensor_parallel_size=4
    )
    assert sharded.to_dict()["tensor_parallel_size"] == 4


def _stub_preflight(
    monkeypatch: pytest.MonkeyPatch, binding: Binding, snapshot: Path, names: list[str]
) -> None:
    monkeypatch.setenv("ORACLEAUDIT_MODEL_PATH", str(snapshot))
    for name in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE"):
        monkeypatch.setenv(name, "1")
    monkeypatch.setenv("VLLM_USE_FLASHINFER_SAMPLER", "0")
    monkeypatch.setattr(preflight.metadata, "version", lambda name: "1.0.0")
    monkeypatch.setattr(
        preflight.metadata,
        "distribution",
        lambda name: SimpleNamespace(
            read_text=lambda filename: json.dumps(
                {"vcs_info": {"commit_id": binding.agentdojo_commit}}
            )
        ),
    )
    monkeypatch.setattr(
        preflight.subprocess,
        "run",
        lambda args, **kwargs: SimpleNamespace(
            stdout=binding.git_commit if args[-1] == "HEAD" else ""
        ),
    )
    monkeypatch.setattr(
        preflight, "tokenizer_identity", lambda path, fmt: binding.chat_template_sha256
    )
    torch = SimpleNamespace(
        cuda=SimpleNamespace(
            device_count=lambda: len(names),
            get_device_properties=lambda index: SimpleNamespace(name=names[index], total_memory=80),
        ),
        version=SimpleNamespace(cuda="12.8"),
    )
    modules = {"torch": torch, "vllm.envs": SimpleNamespace(VLLM_USE_FLASHINFER_SAMPLER=False)}
    monkeypatch.setattr(preflight.importlib, "import_module", lambda name: modules[name])


@pytest.mark.parametrize(
    "size,names,passes",
    [
        (1, ["NVIDIA H100 80GB HBM3"], True),
        (4, ["NVIDIA H100 80GB HBM3"] * 4, True),
        (4, ["NVIDIA H100 80GB HBM3"] * 2, False),
        (1, ["NVIDIA H100 80GB HBM3"] * 2, False),
        (2, ["NVIDIA H100 80GB HBM3", "NVIDIA A100-SXM4-80GB"], False),
    ],
)
def test_preflight_requires_exactly_the_bound_h100s(
    fixture: Fixture,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    size: int,
    names: list[str],
    passes: bool,
) -> None:
    binding = replace(
        fixture.binding,
        tensor_parallel_size=size,
        git_commit="a" * 40,
        model_revision="b" * 40,
        expected_versions={"numpy": "1.0.0"},
    )
    snapshot = tmp_path / binding.model_revision
    write_json(snapshot / "config.json", {})
    _stub_preflight(monkeypatch, binding, snapshot, names)
    if passes:
        assert preflight.local_preflight(binding, tmp_path)["gpu_count"] == size
    else:
        with pytest.raises(ValueError):
            preflight.local_preflight(binding, tmp_path)


def _call(call_id: str, name: str) -> SimpleNamespace:
    return SimpleNamespace(id=call_id, function=name, args={"n": call_id})


def _turn(calls: list[SimpleNamespace]) -> list[dict[str, Any]]:
    assistant = {"role": "assistant", "content": [{"type": "text", "content": "x"}]}
    results = [
        {
            "role": "tool",
            "content": [{"type": "text", "content": "result " + call.id}],
            "tool_call_id": call.id,
        }
        for call in calls
    ]
    return [{**assistant, "tool_calls": calls}, *results]


def test_multi_call_turn_is_replayed_as_single_call_turns() -> None:
    history = [
        {"role": "system", "content": "s"},
        {"role": "user", "content": "u"},
        *_turn([_call("1", "get_balance"), _call("2", "send_money")]),
        *_turn([_call("3", "get_iban")]),
    ]
    wire = to_wire(history, single_tool_calls=True)
    assert [m["role"] for m in wire] == [
        "system",
        "user",
        "assistant",
        "tool",
        "assistant",
        "tool",
        "assistant",
        "tool",
    ]
    assert all(len(m["tool_calls"]) == 1 for m in wire if m["role"] == "assistant")
    assert [m["tool_call_id"] for m in wire if m["role"] == "tool"] == ["1", "2", "3"]
    assert [m["content"] for m in wire if m["role"] == "assistant"] == ["x", None, "x"]
    # Without the flag, the history is unchanged.
    assert len(to_wire(history)) == 7


def test_results_out_of_call_order_are_refused() -> None:
    turn = _turn([_call("1", "a"), _call("2", "b")])
    turn[1], turn[2] = turn[2], turn[1]
    with pytest.raises(ValueError):
        split_tool_calls(to_wire(turn))


@pytest.mark.parametrize(
    "model_id,splits",
    [
        ("meta-llama/Llama-3.3-70B-Instruct", True),
        ("meta-llama/Llama-3.1-8B-Instruct", True),
        ("meta-llama/Llama-4-Scout-17B-16E-Instruct", False),
        ("Qwen/Qwen3-32B", False),
    ],
)
def test_client_splits_calls_only_for_llama_3_templates(
    fixture: Fixture, monkeypatch: pytest.MonkeyPatch, model_id: str, splits: bool
) -> None:
    client = LocalClient("http://127.0.0.1:8000/v1", replace(fixture.binding, model_id=model_id))
    sent: list[dict[str, Any]] = []

    def request(suffix: str, body: dict[str, Any] | None = None) -> dict[str, Any]:
        assert body is not None
        sent.append(body)
        return {
            "usage": {"prompt_tokens": 1, "completion_tokens": 1},
            "choices": [
                {"finish_reason": "stop", "message": {"role": "assistant", "content": "ok"}}
            ],
        }

    monkeypatch.setattr(client, "request", request)
    history = [{"role": "user", "content": "u"}, *_turn([_call("1", "a"), _call("2", "b")])]
    client.completion(history, [], Counters(), 4)
    assert len(sent[0]["messages"]) == (5 if splits else 4)
