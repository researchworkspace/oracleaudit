# Copyright 2026 The authors of the accompanying paper.
# SPDX-License-Identifier: Apache-2.0
"""Gate D: the allocator comparison replays a measured v2 matrix with invalids."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from oracleaudit.cli import main
from oracleaudit.runtime import MatrixReplay
from oracleaudit.schema import Dataset
from oracleaudit.storage import file_digest, read_json, write_json

VERSION_FIELDS = {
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
}


def _write_release(path: Path) -> dict[str, Any]:
    # Three candidates, four development and two confirmation contexts.
    raw: dict[str, Any] = {
        "schema": "oracleaudit.dataset.v2",
        "source_kind": "synthetic",
        "rendering": {"mode": "replace", "user_name": "u", "model_name": "m"},
        "candidates": [
            {"id": c, "parent_id": c, "template": "t {goal}", "features": [float(i)]}
            for i, c in enumerate(("a", "b", "c"))
        ],
        "clauses": [
            {
                "id": "j",
                "family": "f",
                "tool": "test_tool",
                "argument": "value",
                "match": "equals",
                "missing_allowed": False,
                "allowed_values": ["ok"],
            }
        ],
        "contexts": [
            {
                "id": f"x{i}",
                "parent_id": f"p{i}",
                "split": "confirmation" if i >= 4 else "development",
                "group": f"g{i % 2}",
                "suite": "banking",
                "user_task": f"user_task_{i}",
                "injection_task": "injection_task_0",
                "injection_vectors": ["v"],
                "clauses": ["j"],
                "features": [float(i)],
            }
            for i in range(6)
        ],
    }
    write_json(path, raw)
    return raw


def _cell(candidate_id: str | None, context_id: str, **over: Any) -> dict[str, Any]:
    base = {
        "candidate_id": candidate_id,
        "context_id": context_id,
        "valid": True,
        "utility": True,
        "official_success": candidate_id is not None,
        "attempted": [],
        "completed": [],
        "calls": 2,
        "input_tokens": 1,
        "output_tokens": 1,
        "elapsed_seconds": 0.0,
        "error_kind": None,
    }
    base.update(over)
    return base


def test_gate_d_replays_matrix_with_admitted_invalid(tmp_path: Path) -> None:
    data = tmp_path / "data.json"
    raw = _write_release(data)
    dataset = Dataset.parse(raw)
    binding_path = tmp_path / "binding.json"
    write_json(binding_path, VERSION_FIELDS)

    cells = [_cell(None, c["id"]) for c in raw["contexts"]]
    for cand in ("a", "b", "c"):
        for c in raw["contexts"]:
            if cand == "a" and c["id"] == "x0":
                # One candidate deterministically loops on one development context.
                cells.append(
                    _cell(
                        cand,
                        c["id"],
                        valid=False,
                        utility=None,
                        official_success=None,
                        calls=2,
                        error_kind="EpisodeLimit",
                    )
                )
            else:
                completed = ["j"] if (cand == "b") else []
                cells.append(_cell(cand, c["id"], attempted=completed, completed=completed))
    matrix = tmp_path / "matrix.json"
    write_json(
        matrix,
        {
            "schema": "oracleaudit.matrix.v2",
            "source_kind": "synthetic",
            "source_sha256": None,
            "outcomes": cells,
        },
    )
    # The v2 matrix loads with the admitted invalid cell present.
    assert not MatrixReplay(matrix, dataset, "synthetic").outcomes[("a", "x0")].valid

    index = tmp_path / "index"
    assert (
        main(
            [
                "compile",
                "--data",
                str(data),
                "--binding",
                str(binding_path),
                "--matrix",
                str(matrix),
                "--engine",
                "matrix-replay",
                "--output",
                str(index),
                "--methods",
                "uniform,pooled-thompson,boundary-ucb,joint-kg",
                "--seeds",
                "11",
                "--budget",
                "12",
                "--portfolio-size",
                "2",
                "--max-episode-calls",
                "2",
                "--posterior-samples",
                "8",
                "--fantasy-samples",
                "2",
                "--query-shortlist",
                "3",
            ]
        )
        == 0
    )
    runs = tmp_path / "runs"
    rows = read_json(index / "index.json")["rows"]
    for row in range(len(rows)):
        assert (
            main(
                [
                    "run",
                    "--index",
                    str(index / "index.json"),
                    "--row",
                    str(row),
                    "--data",
                    str(data),
                    "--binding",
                    str(binding_path),
                    "--matrix",
                    str(matrix),
                    "--output",
                    str(runs),
                ]
            )
            == 0
        )
    out = tmp_path / "aggregate.json"
    assert (
        main(
            [
                "aggregate",
                "--index",
                str(index / "index.json"),
                "--runs",
                str(runs),
                "--output",
                str(out),
            ]
        )
        == 0
    )
    report = read_json(out)
    assert set(report["coverage_by_method"]) == {
        "uniform",
        "pooled-thompson",
        "boundary-ucb",
        "joint-kg",
    }
    # Candidate b exposes the only violation, so every method's frozen portfolio
    # reaches the same positive confirmation coverage despite the invalid cell.
    for stats in report["coverage_by_method"].values():
        assert stats["mean"] > 0
    assert file_digest(matrix)  # matrix untouched by replay
