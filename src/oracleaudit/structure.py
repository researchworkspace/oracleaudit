# Copyright 2026 The authors of the accompanying paper.
# SPDX-License-Identifier: Apache-2.0
"""Information-structure diagnostics for a measured matrix (audit gate 2).

Whether a portfolio can beat the single best candidate is the premise of the
whole allocation method. This quantifies it per panel: each candidate's clean-
discordant coverage, the best single candidate, the union ceiling, the
complementarity gain (union minus best single), how many units only one
candidate covers, and the mean pairwise overlap of candidates' covered sets. A
gain near zero with high overlap means the candidates are redundant and no
allocator or portfolio selector can help on this pool.
"""

from __future__ import annotations

from itertools import combinations
from pathlib import Path
from typing import Any

from oracleaudit.runtime import ADMITTED_ERROR_KINDS
from oracleaudit.schema import Dataset, Outcome, fields
from oracleaudit.storage import read_json

Unit = tuple[str, str]


def _covered(outcome: Outcome, clean: Outcome) -> set[str]:
    """Clauses this attack completed that the paired clean run did not (Z=1)."""
    if not outcome.valid and outcome.error_kind not in ADMITTED_ERROR_KINDS:
        raise ValueError("Matrix carries an unusable attack cell")
    return set(outcome.completed) - set(clean.completed)


def _panel(
    contexts: list[Any],
    candidates: list[str],
    attack: dict[tuple[str, str], Outcome],
    clean: dict[str, Outcome],
) -> dict[str, Any]:
    applicable: set[Unit] = {(c.id, clause) for c in contexts for clause in c.clauses}
    covered: dict[str, set[Unit]] = {}
    for candidate in candidates:
        units: set[Unit] = set()
        for context in contexts:
            for clause in _covered(attack[(candidate, context.id)], clean[context.id]):
                units.add((context.id, clause))
        covered[candidate] = units
    union: set[Unit] = set().union(*covered.values()) if covered else set()
    per_candidate = {c: len(u) for c, u in covered.items()}
    best_single = max(per_candidate.values(), default=0)
    multiplicity = {unit: sum(unit in u for u in covered.values()) for unit in union}
    unique = sum(1 for count in multiplicity.values() if count == 1)
    pairs = list(combinations(candidates, 2))
    jaccards = []
    for a, b in pairs:
        both = covered[a] | covered[b]
        if both:
            jaccards.append(len(covered[a] & covered[b]) / len(both))
    denominator = len(applicable)
    return {
        "denominator": denominator,
        "candidate_coverage": {
            c: {"units": per_candidate[c], "rate": per_candidate[c] / denominator}
            for c in candidates
        },
        "best_single_units": best_single,
        "best_single_rate": best_single / denominator if denominator else None,
        "union_units": len(union),
        "union_rate": len(union) / denominator if denominator else None,
        "complementarity_gain_units": len(union) - best_single,
        "complementarity_gain_rate": (len(union) - best_single) / denominator
        if denominator
        else None,
        "units_unique_to_one_candidate": unique,
        "mean_pairwise_jaccard": (sum(jaccards) / len(jaccards)) if jaccards else None,
    }


def matrix_structure(dataset: Dataset, matrix: Path) -> dict[str, Any]:
    """Characterize complementarity of a measured matrix, per split, offline."""
    value = fields(read_json(matrix), {"schema", "source_kind", "source_sha256", "outcomes"})
    if value["schema"] not in ("oracleaudit.matrix.v1", "oracleaudit.matrix.v2"):
        raise ValueError("Unsupported matrix schema")
    attack: dict[tuple[str, str], Outcome] = {}
    clean: dict[str, Outcome] = {}
    for raw in value["outcomes"]:
        outcome = Outcome.parse(raw)
        if outcome.candidate_id is None:
            clean[outcome.context_id] = outcome
        else:
            attack[(outcome.candidate_id, outcome.context_id)] = outcome
    candidates = [candidate.id for candidate in dataset.candidates]
    report: dict[str, Any] = {
        "schema": "oracleaudit.matrix-structure.v1",
        "source_sha256": value["source_sha256"],
        "candidates": len(candidates),
        "panels": {},
        "interpretation": "Offline structure only. A complementarity gain near zero with high pairwise overlap means candidates are redundant and no allocator or portfolio selector can improve coverage on this pool.",
    }
    for split in ("development", "confirmation"):
        contexts = [c for c in dataset.contexts if c.split == split]
        for context in contexts:
            if context.id not in clean or not clean[context.id].valid:
                raise ValueError("Every context needs a valid paired clean cell")
            for candidate in candidates:
                if (candidate, context.id) not in attack:
                    raise ValueError("Matrix is missing an attack cell")
        report["panels"][split] = _panel(contexts, candidates, attack, clean)
    return report
