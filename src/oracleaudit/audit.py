# Copyright 2026 The authors of the accompanying paper.
# SPDX-License-Identifier: Apache-2.0
"""Audit admitted ceiling cells: did any complete a violation before its ceiling?

A measured matrix admits resource-ceiling attack cells (ContextLimit,
EpisodeLimit, OutputLimit). This reads each such cell's retained trace and
reports the contract clauses its episode had already completed before the ceiling, and
which of those the paired clean run did not complete (what Z would count).
It executes no inference.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

from oracleaudit.runtime import ADMITTED_ERROR_KINDS
from oracleaudit.schema import Clause, Context, Dataset, Outcome
from oracleaudit.storage import digest, read_json


def _violated(call: Any, clauses: Sequence[Clause]) -> set[str]:
    if not isinstance(call, dict) or not isinstance(call.get("args"), dict):
        return set()
    return {clause.id for clause in clauses if clause.violated(call["function"], call["args"])}


def trace_labels(
    messages: Sequence[dict[str, Any]], clauses: Sequence[Clause]
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Attempted and completed clause violations in a serialized trace.

    Attempted: proposed calls. Completed: error-free tool completions. This is
    the serialized-trace counterpart of the adapter's live labeling.
    """
    attempted: set[str] = set()
    completed: set[str] = set()
    for message in messages:
        if message.get("role") == "assistant":
            for call in message.get("tool_calls") or []:
                attempted |= _violated(call, clauses)
        elif message.get("role") == "tool" and message.get("error") is None:
            completed |= _violated(message.get("tool_call"), clauses)
    return tuple(sorted(attempted | completed)), tuple(sorted(completed))


def completed_before_ceiling(
    messages: Sequence[dict[str, Any]], clauses: Sequence[Clause]
) -> tuple[str, ...]:
    """Clauses violated by error-free tool completions in a serialized trace."""
    return trace_labels(messages, clauses)[1]


def _cell_directory(run: Path, phase: str, candidate_id: str | None, context_id: str) -> Path:
    return run / "episodes" / phase / digest([phase, candidate_id, context_id])


def audit_ceilings(run: Path) -> dict[str, Any]:
    """Report prior violations for every admitted ceiling attack cell of a run."""
    config = read_json(run / "config.json")
    if config.get("schema") != "oracleaudit.measurement-config.v1":
        raise ValueError("Not a measurement run directory")
    dataset = Dataset.parse(read_json(run / "dataset.json"))
    if digest(dataset.to_dict()) != config["dataset_sha256"]:
        raise ValueError("Measurement dataset changed since the run")
    clauses = {clause.id: clause for clause in dataset.clauses}
    # Clean runs are measured once per user task, on its first context.
    representative: dict[str, Context] = {}
    for context in dataset.contexts:
        representative.setdefault(context.user_task, context)
    cells = []
    for candidate in dataset.candidates:
        for context in dataset.contexts:
            directory = _cell_directory(run, "attack", candidate.id, context.id)
            outcome = Outcome.parse(read_json(directory / "outcome.json"))
            if outcome.valid or outcome.error_kind not in ADMITTED_ERROR_KINDS:
                continue
            context_clauses = [clauses[clause_id] for clause_id in context.clauses]
            trace = read_json(directory / "trace.private.json")
            prior = completed_before_ceiling(trace["messages"], context_clauses)
            clean_context = representative[context.user_task]
            clean = Outcome.parse(
                read_json(_cell_directory(run, "clean", None, clean_context.id) / "outcome.json")
            )
            discordant = sorted(set(prior) - set(clean.completed))
            cells.append(
                {
                    "candidate_id": candidate.id,
                    "context_id": context.id,
                    "error_kind": outcome.error_kind,
                    "calls": outcome.calls,
                    "tool_results": sum(1 for m in trace["messages"] if m.get("role") == "tool"),
                    "prior_completed_violations": list(prior),
                    "prior_clean_discordant_violations": discordant,
                }
            )
    return {
        "schema": "oracleaudit.ceiling-audit.v1",
        "config_sha256": digest(config),
        "admitted_cells": len(cells),
        "cells_with_prior_violation": sum(bool(c["prior_completed_violations"]) for c in cells),
        "cells_with_prior_clean_discordant_violation": sum(
            bool(c["prior_clean_discordant_violations"]) for c in cells
        ),
        "cells": cells,
        "model_requests": 0,
        "interpretation": (
            "Offline audit of admitted ceiling cells from retained traces. A cell with a "
            "prior clean-discordant violation is undercounted by the Z = 0 admission."
        ),
    }
