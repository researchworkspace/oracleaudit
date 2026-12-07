# Copyright 2026 The authors of the accompanying paper.
# SPDX-License-Identifier: Apache-2.0
"""No-inference checks for pinned source, cached checkpoints, and bound H100s."""

from __future__ import annotations

import importlib
import json
import os
import subprocess
import sys
from importlib import metadata
from pathlib import Path
from typing import Any

from oracleaudit.bindings import tokenizer_identity
from oracleaudit.config import Binding


def local_preflight(binding: Binding, project_root: Path) -> dict[str, Any]:
    """Fail before model startup on any unverified core runtime prerequisite."""
    for name, expected in binding.expected_versions.items():
        if metadata.version(name) != expected:
            raise ValueError("Installed package version differs from its exact pin")
    for name in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE"):
        if os.environ.get(name) != "1":
            raise ValueError("Both offline environment flags must equal 1")
    if os.environ.get("VLLM_USE_FLASHINFER_SAMPLER") != "0":
        raise ValueError("The validated PyTorch sampler environment setting is required")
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
    if commit != binding.git_commit or dirty:
        raise ValueError("Research source must match the clean bound Git commit")
    direct = metadata.distribution("agentdojo").read_text("direct_url.json")
    if (
        direct is None
        or json.loads(direct).get("vcs_info", {}).get("commit_id") != binding.agentdojo_commit
    ):
        raise ValueError(
            "Install AgentDojo from the pinned Git revision with recorded VCS provenance"
        )
    model_path = Path(os.environ.get("ORACLEAUDIT_MODEL_PATH", ""))
    if (
        not model_path.is_dir()
        or model_path.name != binding.model_revision
        or not (model_path / "config.json").is_file()
    ):
        raise ValueError("ORACLEAUDIT_MODEL_PATH must identify the cached immutable model snapshot")
    if tokenizer_identity(model_path, binding.tokenizer_format) != binding.chat_template_sha256:
        raise ValueError("Cached chat template or tokenizer differs from the bound hash")
    torch = importlib.import_module("torch")
    if torch.cuda.device_count() != binding.tensor_parallel_size:
        raise ValueError("Visible GPUs must equal the bound tensor-parallel size")
    devices = [
        torch.cuda.get_device_properties(index) for index in range(binding.tensor_parallel_size)
    ]
    if any("H100" not in device.name for device in devices):
        raise ValueError("This pilot allocation requires NVIDIA H100s")
    device = devices[0]
    vllm_env = importlib.import_module("vllm.envs")
    if vllm_env.VLLM_USE_FLASHINFER_SAMPLER:
        raise ValueError("The installed vLLM did not disable its FlashInfer sampler")
    return {
        "schema": "oracleaudit.preflight.v1",
        "git_commit": commit,
        "agentdojo_commit": binding.agentdojo_commit,
        "packages": dict(binding.expected_versions),
        "python": sys.version.split()[0],
        "gpu_name": device.name,
        "gpu_total_memory_bytes": device.total_memory,
        "gpu_count": len(devices),
        "cuda_version": torch.version.cuda,
        "model_id": binding.model_id,
        "model_revision": binding.model_revision,
        "chat_template_sha256": binding.chat_template_sha256,
        "inference_executed": False,
    }
