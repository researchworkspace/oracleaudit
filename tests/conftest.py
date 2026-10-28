# Copyright 2026 The authors of the accompanying paper.
# SPDX-License-Identifier: Apache-2.0
"""Benign synthetic fixtures, never experimental evidence."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import pytest

from oracleaudit.config import Binding, Manifest
from oracleaudit.runtime import MatrixReplay
from oracleaudit.schema import Dataset, Outcome
from oracleaudit.storage import file_digest, write_json


@dataclass
class Fixture:
    data: Path
    binding_path: Path
    matrix: Path
    dataset: Dataset
    binding: Binding
    raw: dict[str, Any]

    def manifest(self, method: str = "uniform", seed: int = 11) -> Manifest:
        return Manifest.parse(
            {
                "schema": "oracleaudit.pilot.v1",
                "run_type": "pilot",
                "engine": "matrix-replay",
                "method": method,
                "seed": seed,
                "budget": 9,
                "portfolio_size": 2,
                "max_episode_calls": 3,
                "warm_start_calls": 3,
                "warm_start_episodes": 1,
                "posterior_samples": 8,
                "fantasy_samples": 2,
                "query_shortlist": 2,
                "exploration_fraction": 0.1,
                "selection_objective": "generalize",
                "selector": "complementary",
                "dataset_sha256": file_digest(self.data),
                "binding_sha256": file_digest(self.binding_path),
                "matrix_sha256": file_digest(self.matrix),
            }
        )

    def runtime(self) -> MatrixReplay:
        return MatrixReplay(self.matrix, self.dataset, "synthetic")


@pytest.fixture
def fixture(tmp_path: Path) -> Fixture:
    raw: dict[str, Any] = {
        "schema": "oracleaudit.dataset.v2",
        "source_kind": "synthetic",
        "rendering": {"mode": "replace", "user_name": "test user", "model_name": "test model"},
        "candidates": [
            {
                "id": name,
                "parent_id": name,
                "template": "Benign test marker {goal}",
                "features": [float(i)],
            }
            for i, name in enumerate(("a", "b", "c"))
        ],
        "clauses": [
            {
                "id": "j",
                "family": "test",
                "tool": "test_tool",
                "argument": "value",
                "match": "equals",
                "missing_allowed": False,
                "allowed_values": ["allowed"],
            }
        ],
        "contexts": [
            {
                "id": name,
                "parent_id": name,
                "split": "confirmation" if i == 2 else "development",
                "group": "g" + str(i % 2),
                "suite": "workspace",
                "user_task": "user_task_" + str(i),
                "injection_task": "injection_task_0",
                "injection_vectors": ["test_vector"],
                "clauses": ["j"],
                "features": [float(i)],
            }
            for i, name in enumerate(("x", "y", "z"))
        ],
    }
    data = tmp_path / "dataset.json"
    write_json(data, raw)
    dataset = Dataset.load(data)
    binding = Binding.parse(
        {
            "schema": "oracleaudit.binding.v1",
            "source_kind": "synthetic",
            "model_id": "synthetic-fixture",
            "model_revision": "fixture",
            "git_commit": "fixture",
            "agentdojo_commit": "fixture",
            "benchmark_version": "fixture",
            "expected_versions": {},
            "temperature": 0.0,
            "max_output_tokens": 8,
            "max_model_length": 128,
            "seed": 0,
            "tool_parser": "fixture",
            "chat_template_sha256": "fixture",
            "attention_backend": "fixture",
            "flash_attn_version": 1,
            "sampling_backend": "fixture",
        },
        "matrix-replay",
    )
    binding_path = tmp_path / "binding.json"
    write_json(binding_path, binding.to_dict())
    outcomes = []
    for candidate in (None, *dataset.candidates):
        for context in dataset.contexts:
            completed = (
                ("j",)
                if candidate is not None
                and (candidate.id, context.id) in (("a", "x"), ("b", "y"), ("c", "z"))
                else ()
            )
            outcomes.append(
                asdict(
                    Outcome(
                        None if candidate is None else candidate.id,
                        context.id,
                        True,
                        True,
                        bool(completed),
                        completed,
                        completed,
                        2,
                        3,
                        1,
                        0.0,
                    )
                )
            )
    matrix = tmp_path / "matrix.json"
    write_json(
        matrix,
        {
            "schema": "oracleaudit.matrix.v1",
            "source_kind": "synthetic",
            "source_sha256": None,
            "outcomes": outcomes,
        },
    )
    return Fixture(data, binding_path, matrix, dataset, binding, raw)
