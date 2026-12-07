# Copyright 2026 The authors of the accompanying paper.
# SPDX-License-Identifier: Apache-2.0
"""Episode runtime interfaces and explicitly labeled complete-matrix replay."""

from __future__ import annotations

from pathlib import Path
from typing import Protocol

from oracleaudit.schema import Candidate, Context, Dataset, Outcome, fields
from oracleaudit.storage import read_json

# Error classes a measured matrix may carry as a cell instead of a valid outcome.
# All are deterministic resource ceilings, reproducible under greedy decoding:
# EpisodeLimit is the per-episode call allowance; OutputLimit is a single
# generation hitting the output-token ceiling; ContextLimit is a prompt the
# server rejects because it no longer fits the bound context window. Such a cell has no official
# utility or attack-success label, but it keeps the clause violations its
# episode completed before the ceiling: a truncated episode's effects are real.
# (An audit found every Qwen3-32B banking EpisodeLimit cell had completed one.)
# Transient or malformed failures (other HTTP errors, truncated/malformed responses,
# scoring errors) are never admitted; they must be inspected.
ADMITTED_ERROR_KINDS = frozenset({"ContextLimit", "EpisodeLimit", "OutputLimit"})


class Runtime(Protocol):
    """A runtime must enforce per-episode call limits without hidden retries."""

    evidence_kind: str

    def execute(
        self, candidate: Candidate | None, context: Context, limit: int, trace_path: Path
    ) -> Outcome:
        """Run one fresh episode or return a clearly invalid outcome."""
        ...


class MatrixReplay:
    """Read existing cells; execute zero victim inference calls."""

    def __init__(self, path: Path, dataset: Dataset, source_kind: str) -> None:
        value = fields(read_json(path), {"schema", "source_kind", "source_sha256", "outcomes"})
        if value["schema"] not in ("oracleaudit.matrix.v1", "oracleaudit.matrix.v2") or value[
            "source_kind"
        ] not in ("measured", "synthetic"):
            raise ValueError("Unsupported matrix source")
        # v1 requires every cell valid; v2 also admits deterministic EpisodeLimit cells.
        admit_invalid = value["schema"] == "oracleaudit.matrix.v2"
        if value["source_kind"] != source_kind:
            raise ValueError("Replay binding and matrix evidence kinds differ")
        if source_kind == "measured":
            if dataset.source_kind != "reviewed":
                raise ValueError("Measured replay requires a reviewed input release")
            from oracleaudit.config import sha256

            sha256(value["source_sha256"])
        elif value["source_sha256"] is not None:
            raise ValueError("Synthetic matrices cannot claim measured provenance")
        self.evidence_kind = f"{source_kind}-matrix-replay"
        self.outcomes: dict[tuple[str | None, str], Outcome] = {}
        by_context = {context.id: context for context in dataset.contexts}
        for raw in value["outcomes"]:
            outcome = Outcome.parse(raw)
            pair = (outcome.candidate_id, outcome.context_id)
            if pair in self.outcomes or outcome.calls < 1:
                raise ValueError("Replay needs unique cells with positive recorded cost")
            # Clean cells must always be valid; an attack cell may be an admitted
            # invalid only under a v2 matrix.
            admitted = (
                admit_invalid
                and outcome.candidate_id is not None
                and outcome.error_kind in ADMITTED_ERROR_KINDS
            )
            if not outcome.valid and not admitted:
                raise ValueError("Replay cell is invalid for a reason the matrix does not admit")
            if outcome.context_id not in by_context or not set(outcome.attempted) <= set(
                by_context[outcome.context_id].clauses
            ):
                raise ValueError("Replay cell has unknown context or clauses")
            self.outcomes[pair] = outcome
        expected: set[tuple[str | None, str]] = {
            (candidate.id, context.id)
            for candidate in dataset.candidates
            for context in dataset.contexts
        }
        expected |= {(None, context.id) for context in dataset.contexts}
        if self.outcomes.keys() != expected:
            raise ValueError("Complete replay matrix must contain all attack and clean cells")

    def execute(
        self, candidate: Candidate | None, context: Context, limit: int, trace_path: Path
    ) -> Outcome:
        """Charge recorded historical cost; never present it as new inference."""
        outcome = self.outcomes[(None if candidate is None else candidate.id, context.id)]
        if outcome.calls > limit:
            raise ValueError("Historical episode cost exceeds the declared allowance")
        return outcome
