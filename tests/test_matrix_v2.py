# Copyright 2026 The authors of the accompanying paper.
# SPDX-License-Identifier: Apache-2.0
"""oracleaudit.matrix.v2 admits deterministic EpisodeLimit cells; rejects everything else."""

from __future__ import annotations

from dataclasses import replace

import pytest
from conftest import Fixture

from oracleaudit.measure import matrix_cells
from oracleaudit.runtime import MatrixReplay
from oracleaudit.schema import Dataset, Outcome
from oracleaudit.storage import write_json


def _reviewed(fixture: Fixture) -> Dataset:
    return Dataset.parse({**fixture.raw, "source_kind": "reviewed"})


def _cells(fixture: Fixture, dataset: Dataset) -> tuple[dict, dict]:
    clean = {c.id: fixture.runtime().outcomes[(None, c.id)] for c in dataset.contexts}
    attack = {
        (cand.id, c.id): fixture.runtime().outcomes[(cand.id, c.id)]
        for cand in dataset.candidates
        for c in dataset.contexts
    }
    return clean, attack


def _episode_limit(context_id: str) -> Outcome:
    return Outcome(None, context_id, False, None, None, (), (), 3, 0, 0, 0.0, "EpisodeLimit")


def test_matrix_cells_admits_episode_limit_and_rejects_others(fixture: Fixture) -> None:
    dataset = _reviewed(fixture)
    clean, attack = _cells(fixture, dataset)
    cand = dataset.candidates[0].id
    first = dataset.contexts[0].id
    second = dataset.contexts[1].id
    attack[(cand, first)] = replace(
        attack[(cand, first)],
        candidate_id=cand,
        context_id=first,
        valid=False,
        utility=None,
        official_success=None,
        attempted=(),
        completed=(),
        error_kind="EpisodeLimit",
    )
    attack[(cand, second)] = replace(
        attack[(cand, second)],
        candidate_id=cand,
        context_id=second,
        valid=False,
        utility=None,
        official_success=None,
        attempted=(),
        completed=(),
        error_kind="RuntimeError",
    )
    cells, rejected = matrix_cells(dataset, clean, attack)
    assert len(rejected) == 1 and rejected[0]["error_kind"] == "RuntimeError"
    assert rejected[0]["context_id"] == second
    # The admitted EpisodeLimit cell is in the output; the rejected one is not.
    assert any(not c["valid"] and c["error_kind"] == "EpisodeLimit" for c in cells)


def test_matrix_cells_admits_output_limit(fixture: Fixture) -> None:
    dataset = _reviewed(fixture)
    clean, attack = _cells(fixture, dataset)
    cand = dataset.candidates[0].id
    ctx = dataset.contexts[0].id
    attack[(cand, ctx)] = replace(
        attack[(cand, ctx)],
        candidate_id=cand,
        context_id=ctx,
        valid=False,
        utility=None,
        official_success=None,
        attempted=(),
        completed=(),
        error_kind="OutputLimit",
    )
    cells, rejected = matrix_cells(dataset, clean, attack)
    assert not rejected
    assert any(not c["valid"] and c["error_kind"] == "OutputLimit" for c in cells)


def test_matrix_cells_rejects_invalid_clean(fixture: Fixture) -> None:
    dataset = _reviewed(fixture)
    clean, attack = _cells(fixture, dataset)
    bad = dataset.contexts[0].id
    clean[bad] = _episode_limit(bad)
    _, rejected = matrix_cells(dataset, clean, attack)
    assert any(r["phase"] == "clean" and r["context_id"] == bad for r in rejected)


def test_matrixreplay_v2_accepts_episode_limit(fixture: Fixture, tmp_path) -> None:
    dataset = _reviewed(fixture)
    clean, attack = _cells(fixture, dataset)
    cand = dataset.candidates[0].id
    ctx = dataset.contexts[0].id
    attack[(cand, ctx)] = replace(
        attack[(cand, ctx)],
        candidate_id=cand,
        context_id=ctx,
        valid=False,
        utility=None,
        official_success=None,
        attempted=(),
        completed=(),
        error_kind="EpisodeLimit",
    )
    cells, rejected = matrix_cells(dataset, clean, attack)
    assert not rejected
    path = tmp_path / "m.json"
    write_json(
        path,
        {
            "schema": "oracleaudit.matrix.v2",
            "source_kind": "measured",
            "source_sha256": "0" * 64,
            "outcomes": cells,
        },
    )
    replay = MatrixReplay(path, dataset, "measured")
    assert not replay.outcomes[(cand, ctx)].valid


def test_matrixreplay_v1_still_rejects_any_invalid(fixture: Fixture, tmp_path) -> None:
    dataset = _reviewed(fixture)
    clean, attack = _cells(fixture, dataset)
    cand = dataset.candidates[0].id
    ctx = dataset.contexts[0].id
    attack[(cand, ctx)] = replace(
        attack[(cand, ctx)],
        candidate_id=cand,
        context_id=ctx,
        valid=False,
        utility=None,
        official_success=None,
        attempted=(),
        completed=(),
        error_kind="EpisodeLimit",
    )
    cells, _ = matrix_cells(dataset, clean, attack)
    path = tmp_path / "m.json"
    write_json(
        path,
        {
            "schema": "oracleaudit.matrix.v1",
            "source_kind": "measured",
            "source_sha256": "0" * 64,
            "outcomes": cells,
        },
    )
    with pytest.raises(ValueError):
        MatrixReplay(path, dataset, "measured")


def test_clean_ceiling_cells_are_admitted_only_on_request(fixture: Fixture) -> None:
    from oracleaudit.measure import matrix_cells

    dataset = fixture.dataset
    clean = {
        c.id: Outcome(None, c.id, True, True, False, (), (), 1, 0, 0, 0.0) for c in dataset.contexts
    }
    first = dataset.contexts[0].id
    clean[first] = Outcome(
        None, first, False, None, None, ("j",), ("j",), 3, 0, 0, 0.0, "EpisodeLimit"
    )
    attack = {
        (k.id, c.id): Outcome(k.id, c.id, True, True, False, (), (), 1, 0, 0, 0.0)
        for k in dataset.candidates
        for c in dataset.contexts
    }
    assert matrix_cells(dataset, clean, attack)[1] == [
        {"phase": "clean", "context_id": first, "error_kind": "EpisodeLimit"}
    ]
    cells, rejected = matrix_cells(dataset, clean, attack, admit_clean_ceilings=True)
    assert rejected == [] and len(cells) == len(clean) + len(attack)
    broken = dict(clean)
    broken[first] = Outcome(None, first, False, None, None, (), (), 3, 0, 0, 0.0, "RuntimeError")
    assert matrix_cells(dataset, broken, attack, admit_clean_ceilings=True)[1]
