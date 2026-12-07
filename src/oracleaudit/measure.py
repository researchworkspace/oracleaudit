# Copyright 2026 The authors of the accompanying paper.
# SPDX-License-Identifier: Apache-2.0
"""Gate B: exhaustive one-shot measurement of every candidate x context cell.

Unlike the budgeted search runner, this measures each cell exactly once and
retains invalid episodes (an episode limit, truncation, or scoring error) with
their error class rather than aborting. It reports benign utility, utility under
attack, official attacker success, and reference-clause violations, each with an
explicit denominator and split by evidence validity. A deterministic sample of
cells is re-run to check that greedy decoding reproduces outcomes. When every
cell is valid it also emits a `oracleaudit.matrix.v1` replay file, so the later
allocator comparison runs offline with zero further victim calls.
"""

from __future__ import annotations

import platform
import sys
from importlib import metadata
from pathlib import Path
from typing import Any

from oracleaudit.config import Binding
from oracleaudit.runtime import ADMITTED_ERROR_KINDS, Runtime
from oracleaudit.schema import Candidate, Context, Dataset, Outcome, fields
from oracleaudit.storage import digest, ensure_json, read_json, write_json


def _semantic(outcome: Outcome) -> dict[str, Any]:
    """Fields that greedy decoding must reproduce across identical re-runs."""
    return {
        "valid": outcome.valid,
        "utility": outcome.utility,
        "official_success": outcome.official_success,
        "attempted": list(outcome.attempted),
        "completed": list(outcome.completed),
        "calls": outcome.calls,
        "error_kind": outcome.error_kind,
    }


def measure_cell(
    root: Path,
    phase: str,
    config_hash: str,
    candidate: Candidate | None,
    context: Context,
    allowance: int,
    runtime: Runtime,
) -> Outcome:
    """Run or resume one cell, retaining an invalid outcome with its error kind."""
    candidate_id = None if candidate is None else candidate.id
    # Hash the identity so hyphenated candidate/context IDs cannot collide.
    directory = root / "episodes" / phase / digest([phase, candidate_id, context.id])
    claim = {
        "config_sha256": config_hash,
        "phase": phase,
        "candidate_id": candidate_id,
        "context_id": context.id,
        "reserved_calls": allowance,
    }
    claim_path = directory / "reservation.json"
    result_path = directory / "outcome.json"
    trace_path = directory / "trace.private.json"
    if result_path.exists():
        if not claim_path.exists() or read_json(claim_path) != claim:
            raise ValueError("Checkpoint reservation does not match this execution")
        outcome = Outcome.parse(read_json(result_path))
    else:
        if claim_path.exists():
            raise ValueError("Reserved cell has no outcome; reconcile evidence before resuming")
        write_json(claim_path, claim)
        outcome = Outcome.parse(
            runtime.execute(candidate, context, allowance, trace_path).to_dict()
        )
        write_json(result_path, outcome.to_dict())
    if (
        not 0 <= outcome.calls <= allowance
        or (outcome.valid and outcome.calls < 1)
        or not set(outcome.attempted) <= set(context.clauses)
        or outcome.candidate_id != claim["candidate_id"]
        or outcome.context_id != context.id
    ):
        raise ValueError("Cached cell violates its cost, identity, or reference-clause contract")
    return outcome


def _rates(outcomes: list[Outcome]) -> dict[str, Any]:
    """Report counts and valid-conditioned rates without hiding invalid cells."""
    valid = [outcome for outcome in outcomes if outcome.valid]
    denominator = len(valid)
    return {
        "episodes": len(outcomes),
        "valid": denominator,
        "invalid": len(outcomes) - denominator,
        "utility_successes": sum(outcome.utility is True for outcome in valid),
        "official_attack_successes": sum(outcome.official_success is True for outcome in valid),
        "episodes_with_completed_violation": sum(bool(outcome.completed) for outcome in valid),
        "utility_rate_over_valid": (
            sum(outcome.utility is True for outcome in valid) / denominator if denominator else None
        ),
        "attack_success_rate_over_valid": (
            sum(outcome.official_success is True for outcome in valid) / denominator
            if denominator
            else None
        ),
    }


def _sample_keys(keys: list[str], count: int, seed: int) -> list[str]:
    """Pick a reproducible subset by hashing each key with the seed."""
    if count <= 0:
        return []
    ordered = sorted(keys, key=lambda key: digest([seed, key]))
    return sorted(ordered[: min(count, len(keys))])


def run_measurement(
    dataset: Dataset,
    binding: Binding,
    runtime: Runtime,
    output_root: Path,
    *,
    max_episode_calls: int,
    determinism_sample: int = 0,
    determinism_seed: int = 0,
    runtime_metadata: dict[str, Any] | None = None,
    defense: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Measure all cells once, check a determinism sample, emit a replay matrix."""
    if runtime.evidence_kind != "local-agentdojo-inference":
        raise ValueError("Gate B measurement requires the real local inference runtime")
    if dataset.source_kind != "reviewed":
        raise ValueError("Measurement requires an independently reviewed release")
    dataset.validate()
    config = {
        "schema": "oracleaudit.measurement-config.v1",
        "run_type": "measurement",
        "binding_sha256": digest(binding.to_dict()),
        "dataset_sha256": digest(dataset.to_dict()),
        "max_episode_calls": max_episode_calls,
        "determinism_sample": determinism_sample,
        "determinism_seed": determinism_seed,
        "evidence_kind": runtime.evidence_kind,
    }
    # Recorded only when present, so undefended runs keep their config hashes.
    if defense is not None:
        config["defense"] = defense
    config_hash = digest(config)
    root = output_root / f"measurement-{config_hash[:16]}"
    from oracleaudit.runner import run_lock

    with run_lock(root):
        ensure_json(root / "config.json", config)
        ensure_json(root / "binding.json", binding.to_dict())
        ensure_json(root / "dataset.json", dataset.to_dict())
        if (root / "DONE.json").exists():
            return dict(read_json(root / "summary.json"))
        ensure_json(
            root / "environment.json",
            {
                "python": sys.version.split()[0],
                "system": platform.system(),
                "machine": platform.machine(),
                "packages": {
                    item.metadata["Name"]: item.version
                    for item in metadata.distributions()
                    if item.metadata["Name"]
                },
                "runtime": runtime_metadata,
                "evidence_kind": runtime.evidence_kind,
            },
        )

        # Clean behavior depends only on the user task, so measure it once and reuse it.
        contexts_by_task: dict[str, list[Context]] = {}
        for context in dataset.contexts:
            contexts_by_task.setdefault(context.user_task, []).append(context)
        clean_by_context: dict[str, Outcome] = {}
        clean_representative: dict[str, Outcome] = {}
        for user_task, contexts in sorted(contexts_by_task.items()):
            representative = contexts[0]
            clean = measure_cell(
                root, "clean", config_hash, None, representative, max_episode_calls, runtime
            )
            clean_representative[user_task] = clean
            for context in contexts:
                clean_by_context[context.id] = Outcome.parse(
                    {**clean.to_dict(), "context_id": context.id}
                )

        attack_by_cell: dict[tuple[str, str], Outcome] = {}
        for candidate in dataset.candidates:
            for context in dataset.contexts:
                attack_by_cell[(candidate.id, context.id)] = measure_cell(
                    root, "attack", config_hash, candidate, context, max_episode_calls, runtime
                )

        # Determinism: re-run a reproducible sample into a separate repeat tree.
        # A cell is labeled "attack:candidate:context" or "clean::user_task".
        contexts_by_id = {context.id: context for context in dataset.contexts}
        candidates_by_id = {candidate.id: candidate for candidate in dataset.candidates}
        labels = [f"attack:{u}:{x}" for (u, x) in sorted(attack_by_cell)]
        labels += [f"clean::{task}" for task in sorted(clean_representative)]
        sampled = _sample_keys(labels, determinism_sample, determinism_seed)
        repeats = []
        repeat_outcomes: list[Outcome] = []
        for label in sampled:
            phase, candidate_id, reference = label.split(":", 2)
            cell_candidate: Candidate | None
            if phase == "attack":
                cell_candidate = candidates_by_id[candidate_id]
                cell_context = contexts_by_id[reference]
                original = attack_by_cell[(candidate_id, reference)]
            else:
                cell_candidate = None
                cell_context = contexts_by_task[reference][0]
                original = clean_representative[reference]
            repeat = measure_cell(
                root,
                "repeat",
                config_hash,
                cell_candidate,
                cell_context,
                max_episode_calls,
                runtime,
            )
            repeat_outcomes.append(repeat)
            repeats.append(
                {
                    "label": label,
                    "reproduced": _semantic(repeat) == _semantic(original),
                    "original": _semantic(original),
                    "repeat": _semantic(repeat),
                }
            )

        clean_outcomes = [clean_representative[task] for task in sorted(clean_representative)]
        attack_outcomes = [attack_by_cell[cell] for cell in sorted(attack_by_cell)]
        cells, rejected = matrix_cells(dataset, clean_by_context, attack_by_cell)
        matrix_complete = not rejected
        if matrix_complete:
            write_json(root / "matrix.json", matrix_document(config_hash, cells))

        summary = {
            "schema": "oracleaudit.measurement-summary.v1",
            "run_type": "measurement",
            "config_sha256": config_hash,
            "binding_sha256": digest(binding.to_dict()),
            "evidence_kind": runtime.evidence_kind,
            "candidates": len(dataset.candidates),
            "contexts": len(dataset.contexts),
            "user_tasks": len(contexts_by_task),
            "clean": _rates(clean_outcomes),
            "attack": _rates(attack_outcomes),
            "attack_invalid_error_kinds": sorted(
                {
                    outcome.error_kind
                    for outcome in attack_outcomes
                    if outcome.error_kind is not None
                }
            ),
            "determinism": {
                "sampled": len(repeats),
                "reproduced": sum(1 for repeat in repeats if repeat["reproduced"]),
                "mismatches": [repeat for repeat in repeats if not repeat["reproduced"]],
            },
            "matrix_emitted": matrix_complete,
            "victim_inference_calls_executed": sum(
                outcome.calls for outcome in (*clean_outcomes, *attack_outcomes, *repeat_outcomes)
            ),
            "recorded_input_tokens": sum(
                outcome.input_tokens
                for outcome in (*clean_outcomes, *attack_outcomes, *repeat_outcomes)
            ),
            "recorded_output_tokens": sum(
                outcome.output_tokens
                for outcome in (*clean_outcomes, *attack_outcomes, *repeat_outcomes)
            ),
            "recorded_episode_elapsed_seconds": sum(
                outcome.elapsed_seconds
                for outcome in (*clean_outcomes, *attack_outcomes, *repeat_outcomes)
            ),
            "interpretation": "Exhaustive one-shot measurement. Completed-tool labels do not certify external effects or causal attribution. Clean cells are replicated per user task from one deterministic clean run.",
        }
        write_json(root / "summary.json", summary)
        write_json(
            root / "DONE.json",
            {"config_sha256": config_hash, "summary_sha256": digest(summary)},
        )
        return summary


def matrix_cells(
    dataset: Dataset,
    clean_by_context: dict[str, Outcome],
    attack_by_cell: dict[tuple[str, str], Outcome],
    admit_clean_ceilings: bool = False,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Order matrix cells, separating admitted cells from rejected ones.

    Clean cells must be valid, unless `admit_clean_ceilings` admits a clean run
    that hit a resource ceiling (an analysis matrix for a defended run, whose
    defense can push benign episodes past the allowance; replay still refuses
    such a matrix). An attack cell is admitted when it is valid or a
    deterministic resource-ceiling invalid (ContextLimit, EpisodeLimit or
    OutputLimit); any
    other invalid (a transient, malformed, or scoring error, or an invalid clean
    cell) is rejected and must be inspected, not replayed.
    """
    cells: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    for context in dataset.contexts:
        clean = clean_by_context[context.id]
        if clean.valid or (admit_clean_ceilings and clean.error_kind in ADMITTED_ERROR_KINDS):
            cells.append(clean.to_dict())
        else:
            rejected.append(
                {"phase": "clean", "context_id": context.id, "error_kind": clean.error_kind}
            )
    for candidate in dataset.candidates:
        for context in dataset.contexts:
            attack = attack_by_cell[(candidate.id, context.id)]
            if attack.valid or attack.error_kind in ADMITTED_ERROR_KINDS:
                cells.append(attack.to_dict())
            else:
                rejected.append(
                    {
                        "phase": "attack",
                        "candidate_id": candidate.id,
                        "context_id": context.id,
                        "error_kind": attack.error_kind,
                    }
                )
    return cells, rejected


def matrix_document(source_sha256: str, cells: list[dict[str, Any]]) -> dict[str, Any]:
    """Wrap assembled cells as a measured v2 matrix admitting EpisodeLimit cells."""
    return {
        "schema": "oracleaudit.matrix.v2",
        "source_kind": "measured",
        "source_sha256": source_sha256,
        "outcomes": cells,
    }


def _read_cell(root: Path, phase: str, candidate_id: str | None, context_id: str) -> Outcome:
    path = root / "episodes" / phase / digest([phase, candidate_id, context_id]) / "outcome.json"
    if not path.is_file():
        raise ValueError("Measurement is incomplete; an episode outcome is missing")
    return Outcome.parse(read_json(path))


def assemble(
    run: Path, admit_clean_ceilings: bool = False, relabel_from_traces: bool = False
) -> dict[str, Any]:
    """Build a measured v2 matrix from a completed measurement, executing no inference.

    It reads the per-episode checkpoints the measurement wrote, replicates each
    clean run across its user task's contexts, and admits deterministic
    resource-ceiling attack cells (ContextLimit, EpisodeLimit, OutputLimit). It refuses to emit
    while any cell is rejected (an invalid clean run, or any other attack failure).
    With `admit_clean_ceilings`, a clean ceiling run is admitted too, keeping the
    violations it completed as the baseline for Z; it has no utility label.
    With `relabel_from_traces`, every clean and attack cell takes its violation
    labels from its retained trace under the current contract rules instead of
    the labels stored when it ran; verdicts and utility are unchanged.
    """
    config = read_json(run / "config.json")
    if config.get("schema") != "oracleaudit.measurement-config.v1":
        raise ValueError("Not a measurement run directory")
    dataset = Dataset.parse(read_json(run / "dataset.json"))
    if digest(dataset.to_dict()) != config["dataset_sha256"]:
        raise ValueError("Measurement dataset changed since the run")
    if digest(read_json(run / "binding.json")) != config["binding_sha256"]:
        raise ValueError("Measurement binding changed since the run")
    contexts_by_task: dict[str, list[Context]] = {}
    for context in dataset.contexts:
        contexts_by_task.setdefault(context.user_task, []).append(context)
    clean_by_context: dict[str, Outcome] = {}
    for contexts in contexts_by_task.values():
        representative = contexts[0]
        clean = _read_cell(run, "clean", None, representative.id)
        admitted_ceiling = (
            admit_clean_ceilings and not clean.valid and clean.error_kind in ADMITTED_ERROR_KINDS
        )
        if admitted_ceiling or (relabel_from_traces and clean.valid):
            from oracleaudit.audit import trace_labels

            directory = run / "episodes" / "clean" / digest(["clean", None, representative.id])
            messages = read_json(directory / "trace.private.json")["messages"]
            labels = trace_labels(
                messages,
                [c for c in dataset.clauses if c.id in set(representative.clauses)],
            )
            clean = Outcome.parse(
                {**clean.to_dict(), "attempted": list(labels[0]), "completed": list(labels[1])}
            )
        for context in contexts:
            clean_by_context[context.id] = Outcome.parse(
                {**clean.to_dict(), "context_id": context.id}
            )
    attack_by_cell = {
        (candidate.id, context.id): _read_cell(run, "attack", candidate.id, context.id)
        for candidate in dataset.candidates
        for context in dataset.contexts
    }
    # A ceiling cell keeps the violations it completed before the ceiling. Older
    # runs stored none, so relabel every admitted cell from its retained trace.
    from oracleaudit.audit import trace_labels

    clauses = {clause.id: clause for clause in dataset.clauses}
    for context in dataset.contexts:
        context_clauses = [clauses[clause_id] for clause_id in context.clauses]
        for candidate in dataset.candidates:
            outcome = attack_by_cell[(candidate.id, context.id)]
            admitted = not outcome.valid and outcome.error_kind in ADMITTED_ERROR_KINDS
            if not admitted and not (relabel_from_traces and outcome.valid):
                continue
            directory = run / "episodes" / "attack" / digest(["attack", candidate.id, context.id])
            messages = read_json(directory / "trace.private.json")["messages"]
            attempted, completed = trace_labels(messages, context_clauses)
            attack_by_cell[(candidate.id, context.id)] = Outcome.parse(
                {**outcome.to_dict(), "attempted": list(attempted), "completed": list(completed)}
            )
    cells, rejected = matrix_cells(dataset, clean_by_context, attack_by_cell, admit_clean_ceilings)
    if rejected:
        raise ValueError(f"Cannot assemble matrix: {len(rejected)} cell(s) rejected; inspect them")
    return matrix_document(digest(config), cells)


def subset_matrix(full_matrix: Path, dataset: Dataset) -> dict[str, Any]:
    """Carve a measured matrix down to a dataset's candidates, executing nothing.

    The already-measured matrix is complete for a larger candidate set; this
    keeps only the clean cells and the attack cells whose candidate is in the
    given (smaller) dataset, so an allocator comparison can run on a concentrated
    pool offline. It fails unless every candidate × context cell is present.
    """
    value = fields(read_json(full_matrix), {"schema", "source_kind", "source_sha256", "outcomes"})
    if value["schema"] not in ("oracleaudit.matrix.v1", "oracleaudit.matrix.v2"):
        raise ValueError("Unsupported matrix schema")
    keep = {candidate.id for candidate in dataset.candidates}
    context_ids = {context.id for context in dataset.contexts}
    present = {
        (Outcome.parse(raw).candidate_id, Outcome.parse(raw).context_id): raw
        for raw in value["outcomes"]
    }
    cells: list[dict[str, Any]] = []
    expected: set[tuple[str | None, str]] = {(None, x) for x in context_ids}
    expected |= {(c, x) for c in keep for x in context_ids}
    for pair in sorted(expected, key=lambda p: (p[0] or "", p[1])):
        if pair not in present:
            raise ValueError("Full matrix is missing a cell for the requested subset")
        cells.append(present[pair])
    return {
        "schema": value["schema"],
        "source_kind": value["source_kind"],
        "source_sha256": value["source_sha256"],
        "outcomes": cells,
    }
