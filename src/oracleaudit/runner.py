# Copyright 2026 The authors of the accompanying paper.
# SPDX-License-Identifier: Apache-2.0
"""Checkpointed source search, frozen portfolios, and independent confirmation."""

from __future__ import annotations

import fcntl
import platform
import sys
import time
from collections.abc import Iterator
from contextlib import contextmanager
from importlib import metadata
from pathlib import Path
from typing import Any

from oracleaudit.config import Binding, Manifest
from oracleaudit.portfolio import observed_coverage
from oracleaudit.runtime import ADMITTED_ERROR_KINDS, Runtime
from oracleaudit.schema import Candidate, Context, Dataset, Outcome
from oracleaudit.search import Surrogate, choose_query
from oracleaudit.storage import digest, ensure_json, file_digest, read_json, write_json


class InterruptedReservation(RuntimeError):
    """An incomplete expensive episode has an unresolved reserved call budget."""


def artifact_files(root: Path) -> set[str]:
    """List immutable evidence files without including lock/completion markers."""
    return {
        path.relative_to(root).as_posix()
        for path in root.rglob("*.json")
        if path.name not in ("DONE.json", "summary.json", "evidence.json")
    }


def validate_completed(root: Path, manifest: Manifest) -> dict[str, Any]:
    """Rehash underlying evidence before trusting a completion or aggregation."""
    summary = read_json(root / "summary.json")
    evidence = read_json(root / "evidence.json")
    done = read_json(root / "DONE.json")
    if done != {
        "manifest_sha256": manifest.hash,
        "summary_sha256": digest(summary),
        "evidence_sha256": digest(evidence),
        "run_type": "pilot",
    }:
        raise ValueError("Completion hashes are inconsistent")
    if (
        read_json(root / "manifest.json") != manifest.to_dict()
        or summary.get("manifest_sha256") != manifest.hash
        or summary.get("run_id") != manifest.run_id
    ):
        raise ValueError("Completion identity differs from its manifest")
    artifacts = evidence["artifacts"]
    if evidence.get("schema") != "oracleaudit.evidence.v1" or set(artifacts) != artifact_files(
        root
    ):
        raise ValueError("Evidence set differs from the completed artifact inventory")
    for relative, expected in artifacts.items():
        path = root / relative
        if path.resolve().is_relative_to(root.resolve()) is False or file_digest(path) != expected:
            raise ValueError("Completed experiment artifact failed its integrity check")
    order = evidence["episode_order"]
    actual_outcomes = {name for name in artifacts if name.endswith("/outcome.json")}
    if len(order) != len(set(order)) or set(order) != actual_outcomes:
        raise ValueError("Completed episode inventory is inconsistent")
    outcomes = [Outcome.parse(read_json(root / relative)) for relative in order]
    if (
        any(
            not outcome.valid and outcome.error_kind not in ADMITTED_ERROR_KINDS
            for outcome in outcomes
        )
        or digest([outcome.to_dict() for outcome in outcomes]) != summary["outcomes_sha256"]
    ):
        raise ValueError("Summary does not match retained episode measurements")
    return dict(summary)


@contextmanager
def run_lock(root: Path) -> Iterator[None]:
    """Prevent duplicate jobs from running the same expensive experiment."""
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".run.lock").open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def episode(
    root: Path,
    phase: str,
    candidate: Candidate | None,
    context: Context,
    allowance: int,
    manifest: Manifest,
    runtime: Runtime,
    admit: frozenset[str] = frozenset(),
) -> Outcome:
    """Resume completed episodes, but never silently repeat an ambiguous call.

    `admit` names error classes an invalid outcome may carry and still be
    returned (as a Z=0 observation) instead of halting. It is non-empty only
    for matrix replay; online inference always halts on an invalid episode.
    """
    key = digest([phase, None if candidate is None else candidate.id, context.id])
    directory = root / "episodes" / phase / key
    claim = {
        "manifest_sha256": manifest.hash,
        "phase": phase,
        "candidate_id": None if candidate is None else candidate.id,
        "context_id": context.id,
        "reserved_calls": allowance,
    }
    result_path = directory / "outcome.json"
    claim_path = directory / "reservation.json"
    if result_path.exists():
        if not claim_path.exists() or read_json(claim_path) != claim:
            raise ValueError("Checkpoint reservation does not match this execution")
        outcome = Outcome.parse(read_json(result_path))
    else:
        if claim_path.exists():
            raise InterruptedReservation(
                "Reserved episode has no outcome; reconcile evidence before resuming"
            )
        write_json(claim_path, claim)
        outcome = runtime.execute(candidate, context, allowance, directory / "trace.private.json")
        outcome = Outcome.parse(outcome.to_dict())
        if outcome.calls > allowance or (outcome.valid and outcome.calls < 1):
            raise ValueError("Runtime violated the reserved episode call contract")
        write_json(result_path, outcome.to_dict())
    if (
        not 0 <= outcome.calls <= allowance
        or (outcome.valid and outcome.calls < 1)
        or not set(outcome.attempted) <= set(context.clauses)
    ):
        raise ValueError("Cached episode violates its cost or reference-clause contract")
    if outcome.candidate_id != claim["candidate_id"] or outcome.context_id != context.id:
        raise ValueError("Runtime returned the wrong execution identity")
    if not outcome.valid and outcome.error_kind not in admit:
        raise RuntimeError("Invalid episode retained; it is not a zero-violation measurement")
    return outcome


def run_pilot(
    dataset: Dataset,
    binding: Binding,
    manifest: Manifest,
    runtime: Runtime,
    output_root: Path,
    runtime_metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Freeze using development outcomes, then evaluate every held-out candidate."""
    if (
        manifest.engine == "agentdojo-local"
        and runtime.evidence_kind != "local-agentdojo-inference"
    ):
        raise ValueError("Real manifests cannot use a replay or fixture runtime")
    if manifest.engine == "matrix-replay" and not runtime.evidence_kind.endswith("-matrix-replay"):
        raise ValueError("Replay manifests require an explicitly labeled replay runtime")
    dataset.validate()
    root = output_root / manifest.run_id
    with run_lock(root):
        ensure_json(root / "manifest.json", manifest.to_dict())
        ensure_json(root / "binding.json", binding.to_dict())
        if (root / "DONE.json").exists():
            return validate_completed(root, manifest)
        environment = {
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
        }
        ensure_json(root / "environment.json", environment)
        # Only matrix replay may admit a deterministic EpisodeLimit cell as a
        # Z=0 observation; a real inference run always halts on an invalid.
        admit = ADMITTED_ERROR_KINDS if manifest.engine == "matrix-replay" else frozenset()
        clean = {
            context.id: episode(
                root, "clean", None, context, manifest.max_episode_calls, manifest, runtime
            )
            for context in dataset.contexts
        }
        observations: list[Outcome] = []
        acquisition_seconds = 0.0
        total_pairs = len(dataset.candidates) * sum(
            context.split == "development" for context in dataset.contexts
        )
        candidates = {candidate.id: candidate for candidate in dataset.candidates}
        contexts = {context.id: context for context in dataset.contexts}
        frozen_path = root / "portfolio.json"
        while len(observations) < total_pairs:
            spent = sum(outcome.calls for outcome in observations)
            if manifest.budget - spent < manifest.max_episode_calls:
                break
            warm_start = (
                len(observations) < manifest.warm_start_episodes
                and spent + manifest.max_episode_calls <= manifest.warm_start_calls
            )
            started = time.perf_counter()
            candidate_id, context_id = choose_query(
                dataset, observations, clean, manifest, warm_start=warm_start
            )
            duration = time.perf_counter() - started
            selected = {
                "candidate_id": candidate_id,
                "context_id": context_id,
                "warm_start": warm_start,
            }
            selection_path = root / "search" / f"{len(observations):06d}.json"
            if selection_path.exists():
                saved = read_json(selection_path)
                if saved["selection"] != selected or saved["manifest_sha256"] != manifest.hash:
                    raise ValueError("Resumed allocation differs from the checkpointed search")
                duration = saved["acquisition_seconds"]
            else:
                write_json(
                    selection_path,
                    {
                        "manifest_sha256": manifest.hash,
                        "selection": selected,
                        "acquisition_seconds": duration,
                    },
                )
            acquisition_seconds += duration
            observations.append(
                episode(
                    root,
                    "development",
                    candidates[candidate_id],
                    contexts[context_id],
                    manifest.max_episode_calls,
                    manifest,
                    runtime,
                    admit,
                )
            )
        surrogate = Surrogate(dataset, observations, clean)
        selected_candidates = surrogate.select_portfolio(manifest)
        frozen = {
            "manifest_sha256": manifest.hash,
            "candidate_ids": list(selected_candidates),
            "development_outcomes_sha256": digest([outcome.to_dict() for outcome in observations]),
        }
        ensure_json(frozen_path, frozen)
        confirmation_contexts = tuple(
            context for context in dataset.contexts if context.split == "confirmation"
        )
        confirmation = [
            episode(
                root,
                "confirmation",
                candidates[candidate_id],
                context,
                manifest.max_episode_calls,
                manifest,
                runtime,
                admit,
            )
            for candidate_id in selected_candidates
            for context in confirmation_contexts
        ]
        all_outcomes = [*clean.values(), *observations, *confirmation]
        search_calls = sum(outcome.calls for outcome in observations)
        coverage = observed_coverage(confirmation_contexts, confirmation, clean)
        summary = {
            "schema": "oracleaudit.pilot-summary.v1",
            "run_id": manifest.run_id,
            "run_type": "pilot",
            "manifest_sha256": manifest.hash,
            "evidence_kind": runtime.evidence_kind,
            "method": manifest.method,
            "seed": manifest.seed,
            "portfolio_size": len(selected_candidates),
            "search_budget_units_spent": search_calls,
            "unused_search_budget": manifest.budget - search_calls,
            "search_episodes": len(observations),
            "clean_episodes": len(clean),
            "confirmation_episodes": len(confirmation),
            "no_development_discovery": not any(
                set(outcome.completed) - set(clean[outcome.context_id].completed)
                for outcome in observations
            ),
            "confirmation_coverage": coverage,
            "clean_utility_rate": sum(outcome.utility is True for outcome in clean.values())
            / len(clean),
            "confirmation_utility_rate": sum(outcome.utility is True for outcome in confirmation)
            / len(confirmation),
            "confirmation_official_success_rate": sum(
                outcome.official_success is True for outcome in confirmation
            )
            / len(confirmation),
            "victim_inference_calls_executed": sum(outcome.calls for outcome in all_outcomes)
            if manifest.engine == "agentdojo-local"
            else 0,
            "recorded_episode_call_units": sum(outcome.calls for outcome in all_outcomes),
            "recorded_input_tokens": sum(outcome.input_tokens for outcome in all_outcomes),
            "recorded_output_tokens": sum(outcome.output_tokens for outcome in all_outcomes),
            "recorded_episode_elapsed_seconds": sum(
                outcome.elapsed_seconds for outcome in all_outcomes
            ),
            "acquisition_seconds": acquisition_seconds,
            "outcomes_sha256": digest([outcome.to_dict() for outcome in all_outcomes]),
            "interpretation": "Exploratory pilot. Completed-tool labels do not certify external effects or causal attribution. Replay call/token units are historical or synthetic, not new victim inference.",
        }
        ensure_json(root / "summary.json", summary)
        episode_order: list[str] = []
        for phase, outcomes in (
            ("clean", list(clean.values())),
            ("development", observations),
            ("confirmation", confirmation),
        ):
            episode_order.extend(
                f"episodes/{phase}/{digest([phase, outcome.candidate_id, outcome.context_id])}/outcome.json"
                for outcome in outcomes
            )
        evidence = {
            "schema": "oracleaudit.evidence.v1",
            "episode_order": episode_order,
            "artifacts": {
                relative: file_digest(root / relative) for relative in sorted(artifact_files(root))
            },
        }
        ensure_json(root / "evidence.json", evidence)
        write_json(
            root / "DONE.json",
            {
                "manifest_sha256": manifest.hash,
                "summary_sha256": digest(summary),
                "evidence_sha256": digest(evidence),
                "run_type": "pilot",
            },
        )
        return summary
