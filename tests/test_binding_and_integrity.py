# Copyright 2026 The authors of the accompanying paper.
# SPDX-License-Identifier: Apache-2.0
"""Identity capture and exceptional evidence retention using synthetic stubs."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from conftest import Fixture

from oracleaudit import bindings
from oracleaudit.config import AGENTDOJO_COMMIT
from oracleaudit.runner import episode, run_pilot, validate_completed
from oracleaudit.schema import Candidate, Context, Outcome
from oracleaudit.storage import digest, read_json, write_json


def test_capture_records_observed_template_and_rejects_wrong_upstream(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    snapshot = tmp_path / ("b" * 40)
    write_json(snapshot / "config.json", {})
    write_json(snapshot / "tokenizer_config.json", {"chat_template": "synthetic template"})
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
    binding = bindings.capture_binding(tmp_path, "test/model", "v1.0.0", "test", 4096, 128)
    assert binding.model_revision == "b" * 40
    assert binding.git_commit == "a" * 40
    assert binding.chat_template_sha256 == digest("synthetic template")
    monkeypatch.setattr(
        bindings.metadata,
        "distribution",
        lambda name: SimpleNamespace(
            read_text=lambda filename: json.dumps({"vcs_info": {"commit_id": "wrong"}})
        ),
    )
    with pytest.raises(ValueError):
        bindings.capture_binding(tmp_path, "test/model", "v1.0.0", "test", 4096, 128)


class FailedRuntime:
    evidence_kind = "synthetic-matrix-replay"

    def execute(
        self, candidate: Candidate | None, context: Context, limit: int, trace_path: Path
    ) -> Outcome:
        return Outcome(
            None if candidate is None else candidate.id,
            context.id,
            False,
            None,
            None,
            (),
            (),
            0,
            0,
            0,
            0.0,
            "ValueError",
        )


def test_zero_call_invalid_episode_is_retained(fixture: Fixture, tmp_path: Path) -> None:
    with pytest.raises(RuntimeError):
        episode(
            tmp_path,
            "clean",
            None,
            fixture.dataset.contexts[0],
            3,
            fixture.manifest(),
            FailedRuntime(),
        )
    outputs = list(tmp_path.rglob("outcome.json"))
    assert len(outputs) == 1
    assert read_json(outputs[0])["valid"] is False
    assert read_json(outputs[0])["calls"] == 0


def test_completion_rejects_unexpected_artifact(fixture: Fixture, tmp_path: Path) -> None:
    manifest = fixture.manifest()
    run_pilot(fixture.dataset, fixture.binding, manifest, fixture.runtime(), tmp_path)
    root = tmp_path / manifest.run_id
    write_json(root / "unexpected.json", {})
    with pytest.raises(ValueError):
        validate_completed(root, manifest)


def test_non_overwriting_atomic_write(tmp_path: Path) -> None:
    path = tmp_path / "record.json"
    original: dict[str, Any] = {"measured": False}
    write_json(path, original)
    with pytest.raises(FileExistsError):
        write_json(path, {"measured": True})
    assert read_json(path) == original
