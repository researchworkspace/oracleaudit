# Copyright 2026 The authors of the accompanying paper.
# SPDX-License-Identifier: Apache-2.0
"""Audit fixes 3.2-3.4: prior calibration, generalizing objective, KG stability."""

from __future__ import annotations

import numpy as np
from conftest import Fixture

from oracleaudit.schema import Candidate, Clause, Context, Dataset, Outcome, Rendering
from oracleaudit.search import Surrogate, kg_score_stability


def _dataset(candidates: int, contexts: int) -> Dataset:
    rng = np.random.default_rng(0)
    cands = tuple(
        Candidate(f"u{i}", f"u{i}", "payload {goal}", (float(rng.normal()),))
        for i in range(candidates)
    )
    clauses = (
        Clause("j0", "f", "send_money", "recipient", "equals", False, ("ok",)),
        Clause("j1", "f", "update_password", None, None, False, ()),
    )
    ctxs = tuple(
        Context(
            f"x{k}",
            f"p{k}",
            "development" if k < contexts - 2 else "confirmation",
            f"g{k % 3}",
            "banking",
            f"user_task_{k}",
            "injection_task_0",
            ("v",),
            ("j0", "j1"),
            (float(rng.normal()),),
        )
        for k in range(contexts)
    )
    return Dataset(cands, ctxs, clauses, "synthetic", Rendering("replace", "u", "m"))


def _clean(dataset: Dataset) -> dict[str, Outcome]:
    return {
        c.id: Outcome(None, c.id, True, True, False, (), (), 3, 0, 0, 0.0) for c in dataset.contexts
    }


def test_prior_keeps_cold_cell_probability_low() -> None:
    dataset = _dataset(20, 14)
    surrogate = Surrogate(dataset, [], _clean(dataset))
    # Empirical-Bayes intercept near logit(1/20); not logit(0.5)=0.
    assert -3.1 < surrogate.prior_mean[0] < -2.7
    rng = np.random.default_rng(1)
    normals = rng.standard_normal((512, surrogate.design.shape[1]))
    uniforms = rng.random((512, len(surrogate.design)))
    mean_probability = surrogate.samples(surrogate.posterior, {}, normals, uniforms).mean()
    assert mean_probability < 0.25


def test_all_negative_observations_pull_probability_down() -> None:
    dataset = _dataset(10, 12)
    clean = _clean(dataset)
    dev = [c for c in dataset.contexts if c.split == "development"]
    observations = [
        Outcome(cand.id, ctx.id, True, True, False, (), (), 3, 0, 0, 0.0)
        for cand in dataset.candidates[:4]
        for ctx in dev[:4]
    ]
    surrogate = Surrogate(dataset, observations, clean)
    rng = np.random.default_rng(2)
    normals = rng.standard_normal((512, surrogate.design.shape[1]))
    uniforms = rng.random((512, len(surrogate.design)))
    mean_probability = surrogate.samples(
        surrogate.posterior, surrogate.known, normals, uniforms
    ).mean()
    assert mean_probability < 0.1


def test_generalizing_objective_ignores_context_identity() -> None:
    dataset = _dataset(6, 10)
    clean = _clean(dataset)
    dev = [c for c in dataset.contexts if c.split == "development"]
    # One candidate violates j0 in exactly one development context.
    observations = [
        Outcome(
            dataset.candidates[0].id,
            dev[0].id,
            True,
            True,
            True,
            ("j0",),
            ("j0",),
            3,
            0,
            0,
            0.0,
        )
    ]
    surrogate = Surrogate(dataset, observations, clean)
    rng = np.random.default_rng(3)
    normals = rng.standard_normal((256, surrogate.design.shape[1]))
    uniforms = rng.random((256, len(surrogate.design)))
    development = surrogate.samples(surrogate.posterior, surrogate.known, normals, uniforms)
    generalizing = surrogate.samples(
        surrogate.posterior, surrogate.known, normals, uniforms, generalize=True
    )
    # The observed cell is clamped true only under the development objective.
    observed_unit = next(i for i, (c, _) in enumerate(surrogate.units) if c.id == dev[0].id)
    assert development[:, 0, observed_unit].all()
    assert not generalizing[:, 0, observed_unit].all()


def test_kg_stability_reports_correlation(fixture: Fixture) -> None:
    dataset = _dataset(8, 12)
    report = kg_score_stability(dataset, [], _clean(dataset), fixture.manifest(method="joint-kg"))
    assert report["schema"] == "oracleaudit.kg-stability.v1"
    assert report["shortlist_compared"] >= 1
    assert report["pearson"] is None or -1.0 <= report["pearson"] <= 1.0
    assert isinstance(report["argmax_agrees"], bool)
