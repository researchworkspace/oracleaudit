# Copyright 2026 The authors of the accompanying paper.
# SPDX-License-Identifier: Apache-2.0
"""Protocol, leakage, portfolio, accounting, and checkpoint integrity checks."""

from __future__ import annotations

import copy
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from conftest import Fixture

from oracleaudit.config import Binding, Manifest
from oracleaudit.portfolio import greedy_portfolio
from oracleaudit.runner import InterruptedReservation, episode, run_pilot, validate_completed
from oracleaudit.schema import METHODS, Candidate, Clause, Context, Dataset, Outcome
from oracleaudit.search import Surrogate, choose_query
from oracleaudit.storage import digest, read_json, write_json


@pytest.mark.parametrize("field", ["parent_id", "user_task"])
def test_parent_leakage_rejected(fixture: Fixture, tmp_path: Path, field: str) -> None:
    raw = copy.deepcopy(fixture.raw)
    raw["contexts"][2][field] = raw["contexts"][0][field]
    path = tmp_path / "leaking.json"
    write_json(path, raw)
    with pytest.raises(ValueError):
        Dataset.load(path)


@pytest.mark.parametrize(
    "change",
    [
        {"calls": True},
        {"completed": ["j"], "attempted": []},
        {"valid": False},
        {"utility": None},
        {"extra": 0},
        {"elapsed_seconds": -1},
    ],
)
def test_invalid_outcome_rejected(change: dict[str, object]) -> None:
    value = Outcome("a", "x", True, True, False, (), (), 2, 0, 0, 0.0).to_dict()
    value.update(change)
    with pytest.raises(ValueError):
        Outcome.parse(value)


def test_clause_json_identity_is_type_sensitive() -> None:
    clause = Clause("j", "test", "test_tool", "value", "equals", False, (1,))
    assert not clause.violated("test_tool", {"value": 1})
    assert not clause.violated("test_tool", {"value": 1.0})
    assert clause.violated("test_tool", {"value": True})
    assert clause.violated("test_tool", {})
    assert not clause.violated("different_tool", {})


def test_portfolio_prefers_complement_over_duplicate() -> None:
    samples = np.array([[[True, False], [True, False], [False, True]]], dtype=np.bool_)
    selected, value = greedy_portfolio(samples, 2)
    assert selected == (0, 2)
    assert value == 1.0


def test_clean_violation_is_fixed_zero_without_pseudo_evidence(fixture: Fixture) -> None:
    clean = {c.id: fixture.runtime().outcomes[(None, c.id)] for c in fixture.dataset.contexts}
    clean["x"] = replace(clean["x"], attempted=("j",), completed=("j",))
    surrogate = Surrogate(fixture.dataset, [], clean)
    assert not surrogate.known
    # With no fittable observations the posterior equals the empirical-Bayes prior:
    # a low base-rate intercept, zero elsewhere.
    assert np.array_equal(surrogate.posterior.mean, surrogate.prior_mean)
    assert surrogate.prior_mean[0] < 0
    assert not surrogate.prior_mean[1:].any()
    samples = surrogate.samples(
        surrogate.posterior,
        {},
        np.zeros((8, surrogate.design.shape[1])),
        np.zeros((8, len(surrogate.design))),
    )
    assert not samples[:, :, 0].any()
    assert samples[:, :, 1].all()


@pytest.mark.parametrize("method", METHODS)
def test_allocators_never_receive_confirmation_and_are_deterministic(
    fixture: Fixture, method: str
) -> None:
    runtime = fixture.runtime()
    clean = {c.id: runtime.outcomes[(None, c.id)] for c in fixture.dataset.contexts}
    manifest = fixture.manifest(method)
    first = choose_query(fixture.dataset, [], clean, manifest)
    assert first == choose_query(fixture.dataset, [], clean, manifest)
    assert first[1] in ("x", "y")
    second = choose_query(fixture.dataset, [runtime.outcomes[first]], clean, manifest)
    assert second != first
    with pytest.raises(ValueError):
        choose_query(fixture.dataset, [runtime.outcomes[("a", "z")]], clean, manifest)
    with pytest.raises(ValueError):
        Surrogate(fixture.dataset, [runtime.outcomes[("a", "z")]], clean)


class CountingRuntime:
    evidence_kind = "synthetic-matrix-replay"

    def __init__(self, fixture: Fixture) -> None:
        self.delegate = fixture.runtime()
        self.calls = 0

    def execute(
        self, candidate: Candidate | None, context: Context, limit: int, trace_path: Path
    ) -> Outcome:
        self.calls += 1
        return self.delegate.execute(candidate, context, limit, trace_path)


@pytest.mark.parametrize("method", METHODS)
def test_full_pipeline_budget_freeze_and_cached_resume(
    fixture: Fixture, tmp_path: Path, method: str
) -> None:
    runtime = CountingRuntime(fixture)
    manifest = fixture.manifest(method)
    output = tmp_path / "runs"
    summary = run_pilot(fixture.dataset, fixture.binding, manifest, runtime, output)
    assert summary["evidence_kind"] == "synthetic-matrix-replay"
    assert summary["victim_inference_calls_executed"] == 0
    assert summary["search_budget_units_spent"] <= manifest.budget
    assert summary["confirmation_episodes"] == manifest.portfolio_size
    assert summary["search_episodes"] == 4
    root = output / manifest.run_id
    assert all(
        read_json(path)["selection"]["context_id"] in ("x", "y")
        for path in (root / "search").glob("*.json")
    )
    frozen = read_json(root / "portfolio.json")
    assert len(frozen["candidate_ids"]) == 2
    calls = runtime.calls
    assert run_pilot(fixture.dataset, fixture.binding, manifest, runtime, output) == summary
    assert runtime.calls == calls
    outcome_path = next((root / "episodes").rglob("outcome.json"))
    outcome_path.write_text("{}\n", encoding="utf-8")
    with pytest.raises(ValueError):
        validate_completed(root, manifest)


def test_ambiguous_reservation_does_not_repeat_call(fixture: Fixture, tmp_path: Path) -> None:
    manifest = fixture.manifest()
    context = fixture.dataset.contexts[0]
    phase = "clean"
    key = digest([phase, None, context.id])
    write_json(
        tmp_path / "episodes" / phase / key / "reservation.json",
        {
            "manifest_sha256": manifest.hash,
            "phase": phase,
            "candidate_id": None,
            "context_id": context.id,
            "reserved_calls": 3,
        },
    )
    runtime = CountingRuntime(fixture)
    with pytest.raises(InterruptedReservation):
        episode(tmp_path, phase, None, context, 3, manifest, runtime)
    assert runtime.calls == 0


def test_completed_episode_can_resume_after_process_interruption(
    fixture: Fixture, tmp_path: Path
) -> None:
    runtime = CountingRuntime(fixture)
    context = fixture.dataset.contexts[0]
    first = episode(tmp_path, "clean", None, context, 3, fixture.manifest(), runtime)
    second = episode(tmp_path, "clean", None, context, 3, fixture.manifest(), runtime)
    assert second == first
    assert runtime.calls == 1


def test_real_binding_rejects_synthetic_identity(fixture: Fixture) -> None:
    with pytest.raises(ValueError):
        Binding.parse(fixture.binding.to_dict(), "agentdojo-local")


def test_measured_replay_cannot_relabel_synthetic_provenance(fixture: Fixture) -> None:
    raw = fixture.binding.to_dict()
    raw["source_kind"] = "measured"
    with pytest.raises(ValueError):
        Binding.parse(raw, "matrix-replay")


def test_manifest_cannot_underreserve_or_claim_paper_run(fixture: Fixture) -> None:
    raw = fixture.manifest().to_dict()
    raw["max_episode_calls"] = raw["budget"] + 1
    with pytest.raises(ValueError):
        Manifest.parse(raw)
    raw = fixture.manifest().to_dict()
    raw["run_type"] = "paper"
    with pytest.raises(ValueError):
        Manifest.parse(raw)


def test_topk_selector_differs_from_complementary_on_redundancy() -> None:
    from oracleaudit.portfolio import topk_portfolio

    # Candidates 0 and 1 cover the same unit (redundant, high individual score);
    # candidate 2 covers the complementary unit alone.
    samples = np.array(
        [[[True, False], [True, False], [False, True]]],
        dtype=np.bool_,
    )
    greedy_sel, greedy_val = greedy_portfolio(samples, 2)
    topk_sel, topk_val = topk_portfolio(samples, 2)
    assert greedy_sel == (0, 2) and greedy_val == 1.0
    # Top-K takes the two highest individual scorers (0 and 1), missing the
    # complementary unit, so it covers less.
    assert topk_sel == (0, 1) and topk_val == 0.5
