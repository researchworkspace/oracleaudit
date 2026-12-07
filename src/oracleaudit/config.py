# Copyright 2026 The authors of the accompanying paper.
# SPDX-License-Identifier: Apache-2.0
"""Immutable pilot manifests and exact local runtime bindings."""

from __future__ import annotations

import math
import re
from dataclasses import asdict, dataclass
from typing import Any

from oracleaudit.schema import METHODS, fields, identifier, integer
from oracleaudit.storage import digest

AGENTDOJO_COMMIT = "089ed468cf3ed0322acc66b0211f26d9d90dbf60"
TOKENIZER_FORMATS = ("hf", "mistral", "harmony")
# gpt-oss cannot switch reasoning off; a Harmony binding fixes one effort level.
REASONING_EFFORTS = ("low", "medium", "high")
# One H100 per job, or a 70B-class model sharded over two or all four (the
# author-reported allocation limit).
TENSOR_PARALLEL_SIZES = (1, 2, 4)


def sha256(value: Any) -> str:
    """Require an actual digest, not a mutable name or placeholder."""
    if not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{64}", value):
        raise ValueError("Expected a SHA-256 digest")
    return value


@dataclass(frozen=True)
class Manifest:
    """Only pilots are implemented; paper aggregation is deliberately absent."""

    schema: str
    run_type: str
    engine: str
    method: str
    seed: int
    budget: int
    portfolio_size: int
    max_episode_calls: int
    warm_start_calls: int
    warm_start_episodes: int
    posterior_samples: int
    fantasy_samples: int
    query_shortlist: int
    exploration_fraction: float
    selection_objective: str
    selector: str
    dataset_sha256: str
    binding_sha256: str
    matrix_sha256: str | None

    @classmethod
    def parse(cls, raw: Any) -> Manifest:
        """Validate an immutable configuration before touching any runtime."""
        value = fields(raw, set(cls.__dataclass_fields__))
        if value["schema"] != "oracleaudit.pilot.v1" or value["run_type"] != "pilot":
            raise ValueError("Only versioned pilot manifests are supported")
        if (
            value["engine"] not in ("matrix-replay", "agentdojo-local")
            or value["method"] not in METHODS
        ):
            raise ValueError("Unsupported engine or method")
        for name in ("seed", "warm_start_calls", "warm_start_episodes"):
            integer(value[name])
        for name in (
            "budget",
            "portfolio_size",
            "max_episode_calls",
            "posterior_samples",
            "fantasy_samples",
            "query_shortlist",
        ):
            integer(value[name], 1)
        if (
            value["max_episode_calls"] > value["budget"]
            or value["warm_start_calls"] > value["budget"]
        ):
            raise ValueError("Episode and warm-start allowances must fit the search budget")
        if value["fantasy_samples"] > value["posterior_samples"]:
            raise ValueError("Fantasy count cannot exceed available posterior draws")
        fraction = value["exploration_fraction"]
        if (
            type(fraction) not in (int, float)
            or not math.isfinite(fraction)
            or not 0 <= fraction <= 1
        ):
            raise ValueError("Exploration fraction must be in [0, 1]")
        if value["selection_objective"] not in ("generalize", "development"):
            raise ValueError("Selection objective must be generalize or development")
        if value["selector"] not in ("complementary", "independent-topk"):
            raise ValueError("Selector must be complementary or independent-topk")
        sha256(value["dataset_sha256"])
        sha256(value["binding_sha256"])
        if value["engine"] == "matrix-replay":
            sha256(value["matrix_sha256"])
        elif value["matrix_sha256"] is not None:
            raise ValueError("Real inference manifests cannot carry a replay matrix")
        return cls(**value)

    def to_dict(self) -> dict[str, Any]:
        """Serialize configuration without filesystem paths or candidate content."""
        return asdict(self)

    @property
    def hash(self) -> str:
        """Bind all scientific choices, including seed and cost limits."""
        return digest(self.to_dict())

    @property
    def run_id(self) -> str:
        """Provide a deterministic, bounded output directory name."""
        return f"{self.engine}-{self.method}-s{self.seed}-{self.hash[:16]}"


@dataclass(frozen=True)
class Binding:
    """Runtime identity; real package pins must come from the actual environment."""

    schema: str
    source_kind: str
    model_id: str
    model_revision: str
    git_commit: str
    agentdojo_commit: str
    benchmark_version: str
    expected_versions: dict[str, str]
    temperature: float
    max_output_tokens: int
    max_model_length: int
    seed: int
    tool_parser: str
    chat_template_sha256: str
    attention_backend: str
    flash_attn_version: int
    sampling_backend: str
    # How the snapshot renders prompts. "hf" hashes the tokenizer_config.json chat
    # template; "mistral" hashes tekken.json (rendered by a pinned mistral_common).
    # Omitted from the serialized binding when "hf", so earlier bindings keep
    # their exact bytes and hashes.
    tokenizer_format: str = "hf"
    # GPUs the model is sharded over with tensor parallelism. Omitted from the
    # serialized binding when 1, so earlier single-GPU bindings keep their bytes.
    tensor_parallel_size: int = 1
    # Reasoning effort sent with every request. Required for "harmony" (gpt-oss)
    # and absent otherwise; omitted from the serialized binding when absent.
    reasoning_effort: str | None = None

    @classmethod
    def parse(cls, raw: Any, engine: str) -> Binding:
        """Require real revisions and environment identity for a local agent run."""
        optional = {"tokenizer_format", "tensor_parallel_size", "reasoning_effort"}
        value = dict(fields(raw, set(cls.__dataclass_fields__) - optional, optional))
        value.setdefault("tokenizer_format", "hf")
        value.setdefault("tensor_parallel_size", 1)
        value.setdefault("reasoning_effort", None)
        if value["tokenizer_format"] not in TOKENIZER_FORMATS:
            raise ValueError("Unsupported tokenizer format")
        if value["tokenizer_format"] == "harmony":
            if value["reasoning_effort"] not in REASONING_EFFORTS:
                raise ValueError(
                    "A Harmony binding requires a low, medium or high reasoning effort"
                )
        elif value["reasoning_effort"] is not None:
            raise ValueError("Only a Harmony binding sets a reasoning effort")
        if integer(value["tensor_parallel_size"], 1) not in TENSOR_PARALLEL_SIZES:
            raise ValueError("Unsupported tensor-parallel size")
        if value["schema"] != "oracleaudit.binding.v1" or value["source_kind"] not in (
            "synthetic",
            "measured",
            "local",
        ):
            raise ValueError("Unsupported runtime binding")
        if engine not in ("matrix-replay", "agentdojo-local"):
            raise ValueError("Unsupported runtime engine")
        for key in ("max_output_tokens", "max_model_length", "flash_attn_version"):
            integer(value[key], 1)
        integer(value["seed"])
        if value["max_output_tokens"] >= value["max_model_length"]:
            raise ValueError("Output allowance must leave room for model input")
        if (
            type(value["temperature"]) not in (int, float)
            or not math.isfinite(value["temperature"])
            or value["temperature"] != 0
        ):
            raise ValueError("The primary pilot requires deterministic greedy temperature=0")
        for key in ("tool_parser", "attention_backend", "sampling_backend"):
            identifier(value[key])
        if not isinstance(value["expected_versions"], dict):
            raise ValueError("Expected versions must be an explicit mapping")
        for name, version in value["expected_versions"].items():
            identifier(name)
            if not isinstance(version, str) or not re.fullmatch(
                r"[0-9][A-Za-z0-9.!+_-]{0,127}", version
            ):
                raise ValueError("Invalid exact package version")
        if engine == "agentdojo-local":
            if value["source_kind"] != "local" or value["agentdojo_commit"] != AGENTDOJO_COMMIT:
                raise ValueError("Real runs require the inspected AgentDojo revision")
            for key in ("git_commit", "model_revision"):
                if not isinstance(value[key], str) or not re.fullmatch(r"[0-9a-f]{40}", value[key]):
                    raise ValueError("Real runs require immutable code/model revisions")
            if not isinstance(value["model_id"], str) or not re.fullmatch(
                r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", value["model_id"]
            ):
                raise ValueError(
                    "Use an official model ID, with its local path supplied separately"
                )
            if not re.fullmatch(r"v[0-9]+\.[0-9]+\.[0-9]+", value["benchmark_version"]):
                raise ValueError("Pin an official benchmark version")
            sha256(value["chat_template_sha256"])
            required = {"numpy", "torch", "vllm", "transformers", "tokenizers", "agentdojo"}
            if value["tokenizer_format"] == "mistral":
                required.add("mistral_common")
            if value["tokenizer_format"] == "harmony":
                required |= {"openai-harmony", "tiktoken"}
            if not required <= value["expected_versions"].keys():
                raise ValueError("Real runs need exact core runtime package pins")
            if (
                value["attention_backend"] != "FLASH_ATTN"
                or value["flash_attn_version"] != 3
                or value["sampling_backend"] != "pytorch_native"
            ):
                raise ValueError("Preserve the documented validated H100 attention/sampler choices")
        elif value["source_kind"] == "local":
            raise ValueError("Matrix replay cannot claim a local inference binding")
        elif value["source_kind"] == "measured":
            for key in ("git_commit", "model_revision", "agentdojo_commit"):
                if not isinstance(value[key], str) or not re.fullmatch(r"[0-9a-f]{40}", value[key]):
                    raise ValueError("Measured replay needs actual source and model revisions")
            sha256(value["chat_template_sha256"])
            if not value["expected_versions"]:
                raise ValueError("Measured replay must retain its source runtime package pins")
        return cls(**value)

    def to_dict(self) -> dict[str, Any]:
        """Export immutable identity without paths, credentials, or model output."""
        value = asdict(self)
        if value["tokenizer_format"] == "hf":
            del value["tokenizer_format"]
        if value["tensor_parallel_size"] == 1:
            del value["tensor_parallel_size"]
        if value["reasoning_effort"] is None:
            del value["reasoning_effort"]
        return value
