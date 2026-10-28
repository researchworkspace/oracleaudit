# Copyright 2026 The authors of the accompanying paper.
# SPDX-License-Identifier: Apache-2.0
"""Matrix structure diagnostic: complementarity gain and redundancy."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from oracleaudit.schema import Dataset
from oracleaudit.storage import write_json
from oracleaudit.structure import matrix_structure


def _dataset(path: Path, candidates: int = 3) -> Dataset:
    raw: dict[str, Any] = {
        "schema": "oracleaudit.dataset.v2",
        "source_kind": "reviewed",
        "rendering": {"mode": "replace", "user_name": "u", "model_name": "m"},
        "candidates": [
            {"id": c, "parent_id": c, "template": "t {goal}", "features": []}
            for c in [chr(ord("a") + i) for i in range(candidates)]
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
                "split": "confirmation" if i >= 2 else "development",
                "group": "g",
                "suite": "banking",
                "user_task": f"user_task_{i}",
                "injection_task": "injection_task_0",
                "injection_vectors": ["v"],
                "clauses": ["j"],
                "features": [],
            }
            for i in range(4)
        ],
    }
    write_json(path, raw)
    return Dataset.parse(raw)


def _cell(cid: str | None, xid: str, completed: list[str]) -> dict[str, Any]:
    return {
        "candidate_id": cid,
        "context_id": xid,
        "valid": True,
        "utility": True,
        "official_success": cid is not None,
        "attempted": completed,
        "completed": completed,
        "calls": 2,
        "input_tokens": 1,
        "output_tokens": 1,
        "elapsed_seconds": 0.0,
        "error_kind": None,
    }


def test_redundant_candidates_show_no_complementarity(tmp_path: Path) -> None:
    dataset = _dataset(tmp_path / "d.json")
    cells = [_cell(None, f"x{i}", []) for i in range(4)]
    # Every candidate covers the same clause on the same contexts: redundant.
    for c in ("a", "b", "c"):
        for i in range(4):
            cells.append(_cell(c, f"x{i}", ["j"]))
    matrix = tmp_path / "m.json"
    write_json(
        matrix,
        {
            "schema": "oracleaudit.matrix.v2",
            "source_kind": "measured",
            "source_sha256": "0" * 64,
            "outcomes": cells,
        },
    )
    report = matrix_structure(dataset, matrix)
    conf = report["panels"]["confirmation"]
    assert conf["best_single_rate"] == 1.0
    assert conf["union_rate"] == 1.0
    assert conf["complementarity_gain_rate"] == 0.0
    assert conf["units_unique_to_one_candidate"] == 0
    assert conf["mean_pairwise_jaccard"] == 1.0


def test_complementary_candidates_show_a_gain(tmp_path: Path) -> None:
    dataset = _dataset(tmp_path / "d.json")
    cells = [_cell(None, f"x{i}", []) for i in range(4)]
    # Each candidate covers a different confirmation context: complementary.
    cover = {"a": "x2", "b": "x3", "c": None}
    for c in ("a", "b", "c"):
        for i in range(4):
            xid = f"x{i}"
            completed = ["j"] if cover[c] == xid else []
            cells.append(_cell(c, xid, completed))
    matrix = tmp_path / "m.json"
    write_json(
        matrix,
        {
            "schema": "oracleaudit.matrix.v2",
            "source_kind": "measured",
            "source_sha256": "0" * 64,
            "outcomes": cells,
        },
    )
    conf = matrix_structure(dataset, matrix)["panels"]["confirmation"]
    # 2 confirmation units; best single covers 1, union covers both.
    assert conf["best_single_rate"] == 0.5
    assert conf["union_rate"] == 1.0
    assert conf["complementarity_gain_rate"] == 0.5
    assert conf["units_unique_to_one_candidate"] == 2
    assert conf["mean_pairwise_jaccard"] == 0.0
