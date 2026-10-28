# Copyright 2026 The authors of the accompanying paper.
# SPDX-License-Identifier: Apache-2.0
"""Tokenizer-format identity: HF bindings unchanged, Mistral-native snapshots supported."""

from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from conftest import Fixture

from oracleaudit import bindings
from oracleaudit.config import AGENTDOJO_COMMIT, Binding
from oracleaudit.local_client import Counters, LocalClient
from oracleaudit.server import server_arguments
from oracleaudit.storage import read_json, write_json


def _local(**overrides: Any) -> dict[str, Any]:
    raw: dict[str, Any] = {
        "schema": "oracleaudit.binding.v1",
        "source_kind": "local",
        "model_id": "mistralai/Mistral-Small-3.2-24B-Instruct-2506",
        "model_revision": "b" * 40,
        "git_commit": "a" * 40,
        "agentdojo_commit": AGENTDOJO_COMMIT,
        "benchmark_version": "v1.2.2",
        "expected_versions": {
            name: "1.0.0"
            for name in ("numpy", "torch", "vllm", "transformers", "tokenizers", "agentdojo")
        },
        "temperature": 0.0,
        "max_output_tokens": 2048,
        "max_model_length": 16384,
        "seed": 0,
        "tool_parser": "mistral",
        "chat_template_sha256": "c" * 64,
        "attention_backend": "FLASH_ATTN",
        "flash_attn_version": 3,
        "sampling_backend": "pytorch_native",
    }
    raw.update(overrides)
    return raw


def test_existing_bindings_serialize_to_identical_bytes(fixture: Fixture) -> None:
    # A binding written before tokenizer_format existed must keep its exact
    # serialization, so every recorded run, replay and aggregate keeps its hash.
    stored = read_json(fixture.binding_path)
    assert "tokenizer_format" not in stored
    assert fixture.binding.tokenizer_format == "hf"
    assert fixture.binding.to_dict() == stored


def test_unknown_tokenizer_format_is_rejected(fixture: Fixture) -> None:
    raw = {**fixture.binding.to_dict(), "tokenizer_format": "sentencepiece"}
    with pytest.raises(ValueError):
        Binding.parse(raw, "matrix-replay")


def test_mistral_local_binding_requires_a_mistral_common_pin() -> None:
    with pytest.raises(ValueError):
        Binding.parse(_local(tokenizer_format="mistral"), "agentdojo-local")
    raw = _local(tokenizer_format="mistral")
    raw["expected_versions"] = {**raw["expected_versions"], "mistral_common": "1.12.0"}
    binding = Binding.parse(raw, "agentdojo-local")
    assert binding.tokenizer_format == "mistral"
    assert binding.to_dict()["tokenizer_format"] == "mistral"


def _stub_environment(monkeypatch: pytest.MonkeyPatch, snapshot: Path) -> None:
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


def test_capture_hashes_tekken_bytes_and_pins_mistral_common(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    snapshot = tmp_path / ("b" * 40)
    write_json(snapshot / "config.json", {})
    write_json(snapshot / "params.json", {})
    tekken = b'{"vocab": ["synthetic"]}'
    (snapshot / "tekken.json").write_bytes(tekken)
    _stub_environment(monkeypatch, snapshot)
    binding = bindings.capture_binding(
        tmp_path, "test/model", "v1.0.0", "mistral", 4096, 128, "mistral"
    )
    assert binding.tokenizer_format == "mistral"
    assert binding.chat_template_sha256 == hashlib.sha256(tekken).hexdigest()
    assert "mistral_common" in binding.expected_versions
    assert bindings.tokenizer_identity(snapshot, "mistral") == binding.chat_template_sha256


def test_capture_refuses_a_mistral_snapshot_without_tekken(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    snapshot = tmp_path / ("b" * 40)
    write_json(snapshot / "config.json", {})
    write_json(snapshot / "params.json", {})
    _stub_environment(monkeypatch, snapshot)
    with pytest.raises(ValueError):
        bindings.capture_binding(tmp_path, "test/model", "v1.0.0", "mistral", 4096, 128, "mistral")


def test_server_adds_mistral_native_flags_only_for_mistral(fixture: Fixture) -> None:
    hf = server_arguments(fixture.binding, "opaque-test-snapshot", 8000)
    assert "--tokenizer-mode" not in hf
    mistral = server_arguments(
        replace(fixture.binding, tokenizer_format="mistral"), "opaque-test-snapshot", 8000
    )
    for flag, value in (
        ("--tokenizer-mode", "mistral"),
        ("--config-format", "mistral"),
        ("--load-format", "mistral"),
    ):
        assert mistral[mistral.index(flag) + 1] == value
    # Text-only image limits broke checkpoint loading for this model in vLLM 0.15.1.
    assert "--limit-mm-per-prompt" not in mistral
    # Reproducibility flags are common to both formats.
    assert "--no-enable-prefix-caching" in mistral and "--enforce-eager" in mistral


@pytest.mark.parametrize("tokenizer_format,sends_kwargs", [("hf", True), ("mistral", False)])
def test_client_sends_thinking_switch_only_to_hf_templates(
    fixture: Fixture,
    monkeypatch: pytest.MonkeyPatch,
    tokenizer_format: str,
    sends_kwargs: bool,
) -> None:
    binding = replace(fixture.binding, tokenizer_format=tokenizer_format)
    client = LocalClient("http://127.0.0.1:8000/v1", binding)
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
    client.completion([{"role": "user", "content": "hi"}], [], Counters(), 4)
    assert ("chat_template_kwargs" in sent[0]) is sends_kwargs


def _tool_response(ids: list[str]) -> dict[str, Any]:
    return {
        "usage": {"prompt_tokens": 1, "completion_tokens": 1},
        "choices": [
            {
                "finish_reason": "tool_calls",
                "message": {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": call_id,
                            "type": "function",
                            "function": {"name": "get_balance", "arguments": "{}"},
                        }
                        for call_id in ids
                    ],
                },
            }
        ],
    }


def _episode_ids(client: LocalClient, monkeypatch: pytest.MonkeyPatch, seed: str) -> list[str]:
    # Two completions in one episode; the server's IDs are random per run.
    responses = iter([_tool_response([seed + "a", seed + "b"]), _tool_response([seed + "c"])])
    monkeypatch.setattr(client, "request", lambda suffix, body=None: next(responses))
    counters = Counters()
    ids = []
    for _ in range(2):
        message = client.completion([{"role": "user", "content": "hi"}], [], counters, 4)
        ids += [call["id"] for call in message["tool_calls"]]
    return ids


def test_mistral_tool_call_ids_are_deterministic_and_unique(
    fixture: Fixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    client = LocalClient(
        "http://127.0.0.1:8000/v1", replace(fixture.binding, tokenizer_format="mistral")
    )
    first = _episode_ids(client, monkeypatch, "chatcmpl-tool-random1")
    second = _episode_ids(client, monkeypatch, "chatcmpl-tool-random2")
    assert first == second == ["000010000", "000010001", "000020000"]
    assert all(len(call_id) == 9 and call_id.isalnum() for call_id in first)


def test_hf_tool_call_ids_are_left_as_issued(
    fixture: Fixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    client = LocalClient("http://127.0.0.1:8000/v1", fixture.binding)
    ids = _episode_ids(client, monkeypatch, "chatcmpl-tool-x")
    assert ids == ["chatcmpl-tool-xa", "chatcmpl-tool-xb", "chatcmpl-tool-xc"]


def test_invalid_function_names_are_replaced_only_for_mistral_history() -> None:
    from types import SimpleNamespace

    from oracleaudit.local_client import INVALID_FUNCTION_PLACEHOLDER, to_wire

    fused = "get_users_in_channel" + "0001500000" * 5
    messages = [
        {
            "role": "assistant",
            "content": [{"type": "text", "content": ""}],
            "tool_calls": [
                SimpleNamespace(id="000010000", function=fused, args={}),
                SimpleNamespace(id="000010001", function="", args={}),
                SimpleNamespace(id="000010002", function="get_channels", args={}),
            ],
        }
    ]
    names = [c["function"]["name"] for c in to_wire(messages, sanitize_names=True)[0]["tool_calls"]]
    assert names == [INVALID_FUNCTION_PLACEHOLDER, INVALID_FUNCTION_PLACEHOLDER, "get_channels"]
    raw = [c["function"]["name"] for c in to_wire(messages)[0]["tool_calls"]]
    assert raw == [fused, "", "get_channels"]
