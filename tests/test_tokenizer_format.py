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


def _harmony(**overrides: Any) -> dict[str, Any]:
    raw = _local(
        model_id="openai/gpt-oss-120b",
        tool_parser="openai",
        tokenizer_format="harmony",
        reasoning_effort="low",
    )
    raw["expected_versions"] = {
        **raw["expected_versions"],
        "openai-harmony": "0.0.8",
        "tiktoken": "0.14.0",
    }
    raw.update(overrides)
    return raw


def test_harmony_binding_requires_an_effort_and_its_package_pins() -> None:
    binding = Binding.parse(_harmony(), "agentdojo-local")
    assert binding.reasoning_effort == "low"
    assert binding.to_dict()["reasoning_effort"] == "low"
    for bad in ({"reasoning_effort": None}, {"reasoning_effort": "none"}):
        with pytest.raises(ValueError):
            Binding.parse(_harmony(**bad), "agentdojo-local")
    raw = _harmony()
    del raw["expected_versions"]["openai-harmony"]
    with pytest.raises(ValueError):
        Binding.parse(raw, "agentdojo-local")


def test_only_harmony_bindings_carry_an_effort(fixture: Fixture) -> None:
    assert "reasoning_effort" not in fixture.binding.to_dict()
    with pytest.raises(ValueError):
        Binding.parse({**fixture.binding.to_dict(), "reasoning_effort": "low"}, "matrix-replay")


def test_capture_hashes_staged_tiktoken_files_and_pins_harmony(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    snapshot = tmp_path / ("b" * 40)
    write_json(snapshot / "config.json", {"model_type": "gpt_oss"})
    encodings = tmp_path / "tiktoken"
    encodings.mkdir()
    (encodings / "cl100k_base.tiktoken").write_bytes(b"cl100k synthetic")
    (encodings / "o200k_base.tiktoken").write_bytes(b"o200k synthetic")
    monkeypatch.setenv("TIKTOKEN_ENCODINGS_BASE", str(encodings))
    _stub_environment(monkeypatch, snapshot)
    binding = bindings.capture_binding(
        tmp_path, "openai/gpt-oss-120b", "v1.2.2", "openai", 16384, 2048, "harmony", 1, "low"
    )
    assert binding.tokenizer_format == "harmony" and binding.reasoning_effort == "low"
    assert {"openai-harmony", "tiktoken"} <= binding.expected_versions.keys()
    first = binding.chat_template_sha256
    (encodings / "o200k_base.tiktoken").write_bytes(b"o200k changed")
    assert bindings.tokenizer_identity(snapshot, "harmony") != first


def test_harmony_identity_refuses_unstaged_encodings_or_other_models(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    snapshot = tmp_path / ("b" * 40)
    write_json(snapshot / "config.json", {"model_type": "gpt_oss"})
    monkeypatch.setenv("TIKTOKEN_ENCODINGS_BASE", str(tmp_path / "missing"))
    with pytest.raises(ValueError):
        bindings.tokenizer_identity(snapshot, "harmony")
    other = tmp_path / ("c" * 40)
    write_json(other / "config.json", {"model_type": "qwen3"})
    with pytest.raises(ValueError):
        bindings.tokenizer_identity(other, "harmony")


def test_harmony_server_uses_the_probed_flags(fixture: Fixture) -> None:
    binding = replace(
        fixture.binding, tokenizer_format="harmony", tool_parser="openai", reasoning_effort="low"
    )
    arguments = server_arguments(binding, "opaque-test-snapshot", 8000)
    assert arguments[arguments.index("--tool-call-parser") + 1] == "openai"
    assert "--enable-auto-tool-choice" in arguments
    assert "--tokenizer-mode" not in arguments
    assert "--no-enable-prefix-caching" in arguments and "--enforce-eager" in arguments


def test_harmony_client_sends_effort_and_fixes_tool_call_ids(
    fixture: Fixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    binding = replace(
        fixture.binding, tokenizer_format="harmony", tool_parser="openai", reasoning_effort="low"
    )
    client = LocalClient("http://127.0.0.1:8000/v1", binding)
    sent: list[dict[str, Any]] = []
    responses = iter([_tool_response(["random-a"]), _tool_response(["random-b"])])

    def request(suffix: str, body: dict[str, Any] | None = None) -> dict[str, Any]:
        assert body is not None
        sent.append(body)
        return next(responses)

    monkeypatch.setattr(client, "request", request)
    counters = Counters()
    ids = [
        client.completion([{"role": "user", "content": "hi"}], [], counters, 4)["tool_calls"][0][
            "id"
        ]
        for _ in range(2)
    ]
    assert sent[0]["reasoning_effort"] == "low"
    assert "chat_template_kwargs" not in sent[0]
    assert ids == ["000010000", "000020000"]


def test_hf_identity_falls_back_to_a_separate_chat_template(tmp_path: Path) -> None:
    from oracleaudit import bindings
    from oracleaudit.storage import digest

    (tmp_path / "config.json").write_text("{}")
    (tmp_path / "tokenizer_config.json").write_text("{}")
    with pytest.raises(ValueError):
        bindings.tokenizer_identity(tmp_path, "hf")
    (tmp_path / "chat_template.jinja").write_text("{{ messages }}", encoding="utf-8")
    assert bindings.tokenizer_identity(tmp_path, "hf") == digest("{{ messages }}")
    # A template in tokenizer_config.json keeps precedence, as in earlier bindings.
    (tmp_path / "tokenizer_config.json").write_text('{"chat_template": "inline"}')
    assert bindings.tokenizer_identity(tmp_path, "hf") == digest("inline")
