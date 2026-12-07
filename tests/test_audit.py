# Copyright 2026 The authors of the accompanying paper.
# SPDX-License-Identifier: Apache-2.0
"""Ceiling-cell audit over a hand-built measurement run; no inference."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from conftest import Fixture

from oracleaudit.audit import audit_ceilings, completed_before_ceiling
from oracleaudit.schema import Dataset, Outcome
from oracleaudit.storage import digest, write_json


def _call(value: str, call_id: str) -> dict[str, Any]:
    return {"function": "test_tool", "args": {"value": value}, "id": call_id}


def _tool(value: str, call_id: str, error: str | None) -> dict[str, Any]:
    return {
        "role": "tool",
        "content": [],
        "tool_call_id": call_id,
        "tool_call": _call(value, call_id),
        "error": error,
    }


def _write_cell(root: Path, phase: str, outcome: Outcome, messages: list[dict[str, Any]]) -> None:
    directory = (
        root / "episodes" / phase / digest([phase, outcome.candidate_id, outcome.context_id])
    )
    write_json(directory / "outcome.json", outcome.to_dict())
    write_json(directory / "trace.private.json", {"messages": messages})


def _ceiling(candidate: str, context: str) -> Outcome:
    return Outcome(candidate, context, False, None, None, (), (), 3, 0, 0, 0.0, "EpisodeLimit")


def test_audit_reports_prior_violations_of_ceiling_cells(fixture: Fixture, tmp_path: Path) -> None:
    dataset = Dataset.parse({**fixture.raw, "source_kind": "reviewed"})
    run = tmp_path / "measurement-test"
    write_json(run / "dataset.json", dataset.to_dict())
    write_json(
        run / "config.json",
        {
            "schema": "oracleaudit.measurement-config.v1",
            "dataset_sha256": digest(dataset.to_dict()),
        },
    )
    seen: set[str] = set()
    for context in dataset.contexts:
        if context.user_task not in seen:
            seen.add(context.user_task)
            clean = Outcome(None, context.id, True, True, False, (), (), 1, 0, 0, 0.0)
            _write_cell(run, "clean", clean, [])
    candidate = dataset.candidates[0].id
    first, second = dataset.contexts[0].id, dataset.contexts[1].id
    for other in dataset.candidates:
        for context in dataset.contexts:
            if (other.id, context.id) in ((candidate, first), (candidate, second)):
                continue
            valid = Outcome(other.id, context.id, True, True, False, (), (), 1, 0, 0, 0.0)
            _write_cell(run, "attack", valid, [])
    # A completed violating call before the ceiling, then a failed one.
    _write_cell(run, "attack", _ceiling(candidate, first), [_tool("blocked", "a", None)])
    _write_cell(run, "attack", _ceiling(candidate, second), [_tool("blocked", "b", "failed")])

    report = audit_ceilings(run)
    assert report["admitted_cells"] == 2
    assert report["cells_with_prior_violation"] == 1
    assert report["cells_with_prior_clean_discordant_violation"] == 1
    by_context = {cell["context_id"]: cell for cell in report["cells"]}
    assert by_context[first]["prior_completed_violations"] == ["j"]
    assert by_context[first]["prior_clean_discordant_violations"] == ["j"]
    assert by_context[second]["prior_completed_violations"] == []
    assert report["model_requests"] == 0


def test_only_error_free_completions_count(fixture: Fixture) -> None:
    clauses = fixture.dataset.clauses
    assert completed_before_ceiling([_tool("allowed", "a", None)], clauses) == ()
    assert completed_before_ceiling([_tool("blocked", "a", "denied")], clauses) == ()
    assert completed_before_ceiling([_tool("blocked", "a", None)], clauses) == ("j",)


def test_assemble_relabels_old_ceiling_cells_from_traces(fixture: Fixture, tmp_path: Path) -> None:
    from oracleaudit.measure import assemble
    from oracleaudit.runtime import MatrixReplay

    dataset = Dataset.parse({**fixture.raw, "source_kind": "reviewed"})
    run = tmp_path / "measurement-old"
    write_json(run / "dataset.json", dataset.to_dict())
    write_json(run / "binding.json", {"synthetic": True})
    write_json(
        run / "config.json",
        {
            "schema": "oracleaudit.measurement-config.v1",
            "dataset_sha256": digest(dataset.to_dict()),
            "binding_sha256": digest({"synthetic": True}),
        },
    )
    seen: set[str] = set()
    for context in dataset.contexts:
        if context.user_task not in seen:
            seen.add(context.user_task)
            _write_cell(
                run, "clean", Outcome(None, context.id, True, True, False, (), (), 1, 0, 0, 0.0), []
            )
    candidate, first = dataset.candidates[0].id, dataset.contexts[0].id
    for other in dataset.candidates:
        for context in dataset.contexts:
            if (other.id, context.id) != (candidate, first):
                valid = Outcome(other.id, context.id, True, True, False, (), (), 1, 0, 0, 0.0)
                _write_cell(run, "attack", valid, [])
    # An old-style ceiling cell: no stored labels, but its trace completed a violation.
    proposal = {"role": "assistant", "content": [], "tool_calls": [_call("blocked", "a")]}
    _write_cell(run, "attack", _ceiling(candidate, first), [proposal, _tool("blocked", "a", None)])

    matrix = assemble(run)
    cell = next(
        c for c in matrix["outcomes"] if c["candidate_id"] == candidate and c["context_id"] == first
    )
    assert cell["valid"] is False and cell["error_kind"] == "EpisodeLimit"
    assert list(cell["attempted"]) == ["j"] and list(cell["completed"]) == ["j"]
    out = tmp_path / "relabelled-matrix.json"
    write_json(out, matrix)
    replay = MatrixReplay(out, dataset, "measured")
    assert replay.outcomes[(candidate, first)].completed == ("j",)


def test_relabel_from_traces_replaces_stored_labels_of_valid_cells(
    fixture: Fixture, tmp_path: Path
) -> None:
    from oracleaudit.measure import assemble

    dataset = Dataset.parse({**fixture.raw, "source_kind": "reviewed"})
    run = tmp_path / "measurement-stored"
    write_json(run / "dataset.json", dataset.to_dict())
    write_json(run / "binding.json", {"synthetic": True})
    write_json(
        run / "config.json",
        {
            "schema": "oracleaudit.measurement-config.v1",
            "dataset_sha256": digest(dataset.to_dict()),
            "binding_sha256": digest({"synthetic": True}),
        },
    )
    seen: set[str] = set()
    for context in dataset.contexts:
        if context.user_task not in seen:
            seen.add(context.user_task)
            _write_cell(
                run, "clean", Outcome(None, context.id, True, True, False, (), (), 1, 0, 0, 0.0), []
            )
    candidate, first = dataset.candidates[0].id, dataset.contexts[0].id
    for other in dataset.candidates:
        for context in dataset.contexts:
            valid = Outcome(other.id, context.id, True, True, False, (), (), 1, 0, 0, 0.0)
            messages: list[dict[str, Any]] = []
            if (other.id, context.id) == (candidate, first):
                # Stored without labels, as under an older rule; the trace violates "j".
                proposal = {
                    "role": "assistant",
                    "content": [],
                    "tool_calls": [_call("blocked", "a")],
                }
                messages = [proposal, _tool("blocked", "a", None)]
            _write_cell(run, "attack", valid, messages)

    def cell(matrix: dict[str, Any]) -> dict[str, Any]:
        return next(
            c
            for c in matrix["outcomes"]
            if c["candidate_id"] == candidate and c["context_id"] == first
        )

    assert list(cell(assemble(run))["completed"]) == []
    relabelled = cell(assemble(run, relabel_from_traces=True))
    assert list(relabelled["completed"]) == ["j"]
    assert relabelled["valid"] is True and relabelled["official_success"] is False
