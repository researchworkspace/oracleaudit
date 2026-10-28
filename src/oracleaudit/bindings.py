# Copyright 2026 The authors of the accompanying paper.
# SPDX-License-Identifier: Apache-2.0
"""Capture actual local identities; never invent a pinned runtime."""

from __future__ import annotations

import json
import os
import subprocess
from importlib import metadata
from pathlib import Path

from oracleaudit.config import AGENTDOJO_COMMIT, TOKENIZER_FORMATS, Binding
from oracleaudit.storage import digest, file_digest, read_json


def tokenizer_identity(model_path: Path, tokenizer_format: str) -> str:
    """Hash the snapshot artifact that determines how prompts are rendered.

    "hf" hashes the chat template in tokenizer_config.json. "mistral" hashes the
    exact bytes of tekken.json, which the pinned mistral_common renders with.
    """
    if not (model_path / "config.json").is_file():
        raise ValueError("Cached checkpoint requires its config")
    if tokenizer_format == "hf":
        template = read_json(model_path / "tokenizer_config.json").get("chat_template")
        if template is None:
            raise ValueError("Cached checkpoint requires a native chat template")
        return digest(template)
    if tokenizer_format == "mistral":
        tekken = model_path / "tekken.json"
        if not tekken.is_file() or not (model_path / "params.json").is_file():
            raise ValueError("Mistral-format checkpoint requires tekken.json and params.json")
        return file_digest(tekken)
    raise ValueError("Unsupported tokenizer format")


def capture_binding(
    project_root: Path,
    model_id: str,
    benchmark_version: str,
    tool_parser: str,
    max_model_length: int,
    max_output_tokens: int,
    tokenizer_format: str = "hf",
    tensor_parallel_size: int = 1,
) -> Binding:
    """Bind cached snapshot, source, template, and installed core packages.

    This performs no inference, network access, or GPU allocation. It does not
    certify tool-parser compatibility; the real pilot does that.
    """
    if tokenizer_format not in TOKENIZER_FORMATS:
        raise ValueError("Unsupported tokenizer format")
    model_path = Path(os.environ.get("ORACLEAUDIT_MODEL_PATH", ""))
    template_sha256 = tokenizer_identity(model_path, tokenizer_format)
    commit = subprocess.run(
        ["git", "-C", str(project_root), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    dirty = subprocess.run(
        ["git", "-C", str(project_root), "status", "--porcelain"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    if dirty:
        raise ValueError("Commit the research source before capturing a runtime binding")
    packages = ["numpy", "torch", "vllm", "transformers", "tokenizers", "agentdojo"]
    if tokenizer_format == "mistral":
        packages.append("mistral_common")
    versions = {name: metadata.version(name) for name in packages}
    direct = metadata.distribution("agentdojo").read_text("direct_url.json")
    if (
        direct is None
        or json.loads(direct).get("vcs_info", {}).get("commit_id") != AGENTDOJO_COMMIT
    ):
        raise ValueError("Installed AgentDojo source differs from the inspected revision")
    record: dict[str, object] = {
        "schema": "oracleaudit.binding.v1",
        "source_kind": "local",
        "model_id": model_id,
        "model_revision": model_path.name,
        "git_commit": commit,
        "agentdojo_commit": AGENTDOJO_COMMIT,
        "benchmark_version": benchmark_version,
        "expected_versions": versions,
        "temperature": 0.0,
        "max_output_tokens": max_output_tokens,
        "max_model_length": max_model_length,
        "seed": 0,
        "tool_parser": tool_parser,
        "chat_template_sha256": template_sha256,
        "attention_backend": "FLASH_ATTN",
        "flash_attn_version": 3,
        "sampling_backend": "pytorch_native",
    }
    if tokenizer_format != "hf":
        record["tokenizer_format"] = tokenizer_format
    if tensor_parallel_size != 1:
        record["tensor_parallel_size"] = tensor_parallel_size
    return Binding.parse(record, "agentdojo-local")
