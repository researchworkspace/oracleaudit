# Copyright 2026 The authors of the accompanying paper.
# SPDX-License-Identifier: Apache-2.0
"""Launch an owned offline vLLM server within an existing compute allocation."""

from __future__ import annotations

import os
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Any
from urllib.error import URLError

from oracleaudit.config import Binding
from oracleaudit.local_client import LocalClient
from oracleaudit.preflight import local_preflight
from oracleaudit.storage import digest, write_json

# Mistral-native snapshots (params.json, tekken.json, consolidated weights) are
# served through mistral_common. The vision tower is loaded but never used:
# every episode is text-only. Disabling images with --limit-mm-per-prompt made
# vLLM 0.15.1 skip building the patch merger while still loading its weights,
# which failed at startup (KeyError: 'merging_layer.weight').
MISTRAL_ARGUMENTS = (
    "--tokenizer-mode",
    "mistral",
    "--config-format",
    "mistral",
    "--load-format",
    "mistral",
)


def server_arguments(binding: Binding, model_path: str, port: int) -> list[str]:
    """Construct argument tokens without shell evaluation or paid API fallback."""
    native = list(MISTRAL_ARGUMENTS) if binding.tokenizer_format == "mistral" else []
    # Single-GPU bindings keep their exact earlier argument list.
    tensor_parallel = (
        ["--tensor-parallel-size", str(binding.tensor_parallel_size)]
        if binding.tensor_parallel_size > 1
        else []
    )
    return [
        sys.executable,
        "-m",
        "vllm.entrypoints.openai.api_server",
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--model",
        model_path,
        "--served-model-name",
        binding.model_id,
        "--dtype",
        "bfloat16",
        "--max-model-len",
        str(binding.max_model_length),
        "--max-num-seqs",
        "1",
        "--seed",
        str(binding.seed),
        "--generation-config",
        "vllm",
        "--enable-auto-tool-choice",
        "--tool-call-parser",
        binding.tool_parser,
        "--attention-config",
        '{"backend":"FLASH_ATTN","flash_attn_version":3}',
        # Reproducibility: prefix caching makes an episode's logits depend on what
        # earlier requests left in the KV cache, so identical episodes can diverge
        # by request order; CUDA graph capture adds further nondeterminism. Both
        # are disabled so a measured cell is a function of its inputs alone.
        "--no-enable-prefix-caching",
        "--enforce-eager",
        "--disable-log-requests",
        *native,
        *tensor_parallel,
    ]


def serve(binding: Binding, project_root: Path, receipt: Path, port: int) -> int:
    """Start a single local server; emit its receipt only after identity is checked."""
    if not 1024 <= port <= 65535 or receipt.exists():
        raise ValueError("Use a free unprivileged port and new receipt filename")
    preflight = local_preflight(binding, project_root)
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", port))
    command = server_arguments(binding, os.environ["ORACLEAUDIT_MODEL_PATH"], port)
    started = time.perf_counter()
    # Do not put private snapshot paths or raw vLLM diagnostics into job logs.
    with subprocess.Popen(command, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL) as process:

        def stop(signum: int, frame: Any) -> None:
            process.terminate()

        previous_term = signal.signal(signal.SIGTERM, stop)
        previous_int = signal.signal(signal.SIGINT, stop)
        try:
            client = LocalClient(f"http://127.0.0.1:{port}/v1", binding, timeout=5)
            # Large checkpoints may need longer to load; the default is unchanged.
            startup_limit = int(os.environ.get("ORACLEAUDIT_SERVER_STARTUP_SECONDS", "900"))
            if not 60 <= startup_limit <= 7200:
                raise ValueError("ORACLEAUDIT_SERVER_STARTUP_SECONDS must be 60 to 7200")
            deadline = time.monotonic() + startup_limit
            while time.monotonic() < deadline and process.poll() is None:
                try:
                    client.check_model()
                    write_json(
                        receipt,
                        {
                            "schema": "oracleaudit.owned-server.v1",
                            "binding_sha256": digest(binding.to_dict()),
                            "port": port,
                            "pid": process.pid,
                            "preflight": preflight,
                            "startup_seconds": time.perf_counter() - started,
                        },
                    )
                    return process.wait()
                except (URLError, TimeoutError, ConnectionError):
                    time.sleep(1)
            raise RuntimeError("Local model server did not become ready within the startup limit")
        finally:
            signal.signal(signal.SIGTERM, previous_term)
            signal.signal(signal.SIGINT, previous_int)
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
