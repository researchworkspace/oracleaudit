# Copyright 2026 The authors of the accompanying paper.
# SPDX-License-Identifier: Apache-2.0
"""Exploratory allocation methods and a Laplace/Monte Carlo KG prototype."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from oracleaudit.config import Manifest
from oracleaudit.portfolio import greedy_portfolio, topk_portfolio
from oracleaudit.runtime import ADMITTED_ERROR_KINDS
from oracleaudit.schema import Candidate, Context, Dataset, Outcome


def _usable(outcome: Outcome) -> bool:
    """A development observation is usable if valid, or an admitted invalid (Z=0)."""
    return outcome.valid or outcome.error_kind in ADMITTED_ERROR_KINDS


Pair = tuple[str, str]
FloatArray = NDArray[np.float64]


def sigmoid(value: FloatArray) -> FloatArray:
    """Numerically bounded logistic link for the pilot's small surrogate."""
    return 1.0 / (1.0 + np.exp(-np.clip(value, -35, 35)))


@dataclass
class Posterior:
    """Gaussian Laplace approximation, not a calibrated security certificate."""

    mean: FloatArray
    covariance: FloatArray


class Surrogate:
    """Shared candidate/context/clause effects with reviewed feature interactions."""

    def __init__(
        self, dataset: Dataset, observations: Sequence[Outcome], clean: dict[str, Outcome]
    ) -> None:
        self.candidates = dataset.candidates
        self.contexts = tuple(c for c in dataset.contexts if c.split == "development")
        self.units = tuple(
            (context, clause) for context in self.contexts for clause in context.clauses
        )
        self.rows: dict[tuple[str, str, str], int] = {}
        clause_ids = tuple(c.id for c in dataset.clauses)
        vectors: list[list[float]] = []
        for candidate_index, candidate in enumerate(self.candidates):
            for context, clause in self.units:
                self.rows[(candidate.id, context.id, clause)] = len(vectors)
                vectors.append(
                    self._features(candidate, candidate_index, context, clause, clause_ids)
                )
        self.design = np.asarray(vectors, dtype=np.float64)
        # Columns [1+C, 1+C+X) are the development-context identity one-hot. The
        # generalizing objective zeroes them so portfolio value reflects coverage
        # of a fresh context, not of the specific development contexts observed.
        self.context_columns = range(
            1 + len(self.candidates), 1 + len(self.candidates) + len(self.contexts)
        )
        # A clean violation makes Z identically zero for this task-clause unit.
        # This is a definition, not an additional observed negative to fit.
        self.fixed_zero: set[int] = set()
        for context in self.contexts:
            if context.id not in clean or not clean[context.id].valid:
                raise ValueError("Every development context needs a valid paired clean run")
            if not set(clean[context.id].completed) <= set(context.clauses):
                raise ValueError("Clean run contains an inapplicable clause")
            for candidate in self.candidates:
                self.fixed_zero.update(
                    self.rows[(candidate.id, context.id, clause)]
                    for clause in clean[context.id].completed
                )
        self.known: dict[int, bool] = {}
        self.costs: dict[str, list[int]] = {}
        development = {context.id for context in self.contexts}
        for outcome in observations:
            if (
                outcome.context_id not in development
                or outcome.candidate_id is None
                or not _usable(outcome)
            ):
                raise ValueError("The search surrogate accepts usable development attacks only")
            if outcome.context_id not in clean or not clean[outcome.context_id].valid:
                raise ValueError("Development labels require paired valid clean executions")
            baseline = clean[outcome.context_id]
            context = next(context for context in self.contexts if context.id == outcome.context_id)
            if not set(outcome.completed) <= set(context.clauses):
                raise ValueError("Unknown or inapplicable observed clause")
            for clause in context.clauses:
                index = self.rows[(outcome.candidate_id, context.id, clause)]
                if index in self.known:
                    raise ValueError(
                        "Repeated deterministic observations are not independent evidence"
                    )
                self.known[index] = clause in outcome.completed and clause not in baseline.completed
            self.costs.setdefault(context.group, []).append(outcome.calls)
        # Empirical-Bayes intercept prior: a Beta(1, 19) base rate keeps the
        # prior cell probability near 5% rather than 50%, so a cold or
        # all-negative surrogate does not predict pervasive violations.
        fittable = [value for index, value in self.known.items() if index not in self.fixed_zero]
        rate = (sum(fittable) + 1.0) / (len(fittable) + 20.0)
        self.prior_mean = np.zeros(self.design.shape[1], dtype=np.float64)
        self.prior_mean[0] = math.log(rate / (1.0 - rate))
        self.posterior = self.fit(self.known)

    def _features(
        self,
        candidate: Candidate,
        candidate_index: int,
        context: Context,
        clause: str,
        clause_ids: tuple[str, ...],
    ) -> list[float]:
        candidate_one_hot = [float(i == candidate_index) for i in range(len(self.candidates))]
        context_one_hot = [float(c.id == context.id) for c in self.contexts]
        clause_one_hot = [float(c == clause) for c in clause_ids]
        interactions = [a * b for a in candidate.features for b in context.features]
        return [
            1.0,
            *candidate_one_hot,
            *context_one_hot,
            *clause_one_hot,
            *candidate.features,
            *context.features,
            *interactions,
        ]

    def fit(self, known: dict[int, bool]) -> Posterior:
        """Fit ridge logistic MAP and its Hessian-based covariance from observed cells."""
        dimensions = self.design.shape[1]
        # Ridge shrinks coefficients toward the prior mean, not toward zero, so the
        # intercept is pulled to the low base-rate logit instead of logit(0.5)=0.
        prior_mean = self.prior_mean
        mean = prior_mean.copy()
        known = {index: value for index, value in known.items() if index not in self.fixed_zero}
        if not known:
            return Posterior(mean, np.eye(dimensions, dtype=np.float64))
        indices = sorted(known)
        design = self.design[indices]
        labels = np.asarray([known[index] for index in indices], dtype=np.float64)
        identity = np.eye(dimensions, dtype=np.float64)

        def loss(coefficients: FloatArray) -> float:
            logits = design @ coefficients
            deviation = coefficients - prior_mean
            return float(
                np.logaddexp(0, logits).sum() - labels @ logits + 0.5 * deviation @ deviation
            )

        for _ in range(30):
            probabilities = sigmoid(design @ mean)
            hessian = identity + design.T @ (
                design * (probabilities * (1 - probabilities))[:, None]
            )
            gradient = (mean - prior_mean) + design.T @ (probabilities - labels)
            step = np.linalg.solve(hessian, gradient)
            scale = 1.0
            before = loss(mean)
            while scale > 1e-6 and loss(mean - scale * step) > before:
                scale *= 0.5
            mean -= scale * step
            if float(np.linalg.norm(scale * step)) < 1e-6:
                break
        probabilities = sigmoid(design @ mean)
        hessian = identity + design.T @ (design * (probabilities * (1 - probabilities))[:, None])
        covariance = np.linalg.solve(hessian, identity)
        return Posterior(mean, (covariance + covariance.T) / 2)

    def samples(
        self,
        posterior: Posterior,
        known: dict[int, bool],
        normals: FloatArray,
        uniforms: FloatArray,
        *,
        generalize: bool = False,
    ) -> NDArray[np.bool_]:
        """Draw shared latent coefficients, then conditional Bernoulli outcomes.

        Shared coefficient draws induce predictive dependence. Conditional
        residual independence remains a modeling assumption to ablate. In the
        development objective, observed cells and clean-violation zeros are
        clamped. The generalizing objective instead zeroes context identity and
        clamps nothing, giving posterior-predictive coverage for a fresh context.
        """
        factor = np.linalg.cholesky(posterior.covariance + 1e-10 * np.eye(len(posterior.mean)))
        coefficients = posterior.mean + normals @ factor.T
        design = self.design
        if generalize:
            design = design.copy()
            design[:, self.context_columns] = 0.0
        probabilities = sigmoid(coefficients @ design.T)
        samples = uniforms < probabilities
        if not generalize:
            for index, value in known.items():
                samples[:, index] = value
            for index in self.fixed_zero:
                samples[:, index] = False
        return samples.reshape(len(normals), len(self.candidates), len(self.units))

    def portfolio_samples(
        self,
        manifest: Manifest,
        posterior: Posterior,
        known: dict[int, bool],
        normals: FloatArray,
        uniforms: FloatArray,
    ) -> NDArray[np.bool_]:
        """Draw selection samples under the manifest's declared objective."""
        return self.samples(
            posterior,
            known,
            normals,
            uniforms,
            generalize=manifest.selection_objective == "generalize",
        )

    def select_portfolio(self, manifest: Manifest) -> tuple[str, ...]:
        """Freeze a portfolio under the declared objective, including null discovery."""
        rng = np.random.default_rng(manifest.seed + 1_000_003)
        normals = rng.standard_normal((manifest.posterior_samples, self.design.shape[1]))
        uniforms = rng.random((manifest.posterior_samples, len(self.design)))
        samples = self.portfolio_samples(manifest, self.posterior, self.known, normals, uniforms)
        select = topk_portfolio if manifest.selector == "independent-topk" else greedy_portfolio
        selected, _ = select(samples, manifest.portfolio_size)
        return tuple(self.candidates[index].id for index in selected)


def choose_query(
    dataset: Dataset,
    observations: Sequence[Outcome],
    clean: dict[str, Outcome],
    manifest: Manifest,
    *,
    warm_start: bool = False,
) -> Pair:
    """Choose one unseen development pair; held-out contexts never enter selection."""
    contexts = tuple(c for c in dataset.contexts if c.split == "development")
    seen = {(o.candidate_id, o.context_id) for o in observations}
    available = [
        (candidate.id, context.id)
        for candidate in dataset.candidates
        for context in contexts
        if (candidate.id, context.id) not in seen
    ]
    if not available:
        raise ValueError("No unseen development pair remains")
    context_by_id = {c.id: c for c in contexts}
    candidate_ids = {c.id for c in dataset.candidates}
    if len(seen) != len(observations):
        raise ValueError("Repeated deterministic observations cannot enter allocation")
    for outcome in observations:
        if (
            outcome.context_id not in context_by_id
            or outcome.candidate_id not in candidate_ids
            or not _usable(outcome)
        ):
            raise ValueError("Allocators cannot receive held-out or unusable observations")
        if outcome.context_id not in clean or not clean[outcome.context_id].valid:
            raise ValueError("Allocation requires valid paired clean labels")
    rng = np.random.default_rng(manifest.seed + len(observations) * 104729)

    def random_tie(scores: list[float]) -> Pair:
        maximum = max(scores)
        indices = [index for index, score in enumerate(scores) if score == maximum]
        return available[int(rng.choice(indices))]

    method = "uniform" if warm_start else manifest.method
    if method == "uniform":
        counts = {
            c.group: sum(context_by_id[o.context_id].group == c.group for o in observations)
            for c in contexts
        }
        return random_tie([-float(counts[context_by_id[x].group]) for _, x in available])
    if method == "pooled-thompson":
        scores_by_candidate = {}
        for candidate in dataset.candidates:
            relevant = [o for o in observations if o.candidate_id == candidate.id]
            successes = sum(
                bool(set(o.completed) - set(clean[o.context_id].completed)) for o in relevant
            )
            scores_by_candidate[candidate.id] = float(
                rng.beta(1 + successes, 1 + len(relevant) - successes)
            )
        return random_tie([scores_by_candidate[u] for u, _ in available])
    if method == "boundary-ucb":
        scores = []
        for candidate_id, context_id in available:
            relevant = [
                o
                for o in observations
                if o.candidate_id == candidate_id
                and context_by_id[o.context_id].group == context_by_id[context_id].group
            ]
            successes = sum(
                bool(set(o.completed) - set(clean[o.context_id].completed)) for o in relevant
            )
            scores.append(
                math.inf
                if not relevant
                else successes / len(relevant)
                + math.sqrt(2 * math.log(len(observations) + 1) / len(relevant))
            )
        return random_tie(scores)
    if method != "joint-kg":
        raise ValueError("Unsupported allocation method")
    if float(rng.random()) < manifest.exploration_fraction:
        return available[int(rng.integers(len(available)))]
    surrogate = Surrogate(dataset, observations, clean)
    scores = kg_scores(surrogate, available, context_by_id, manifest, rng)
    return random_tie(scores)


def kg_scores(
    surrogate: Surrogate,
    available: Sequence[Pair],
    context_by_id: dict[str, Context],
    manifest: Manifest,
    rng: np.random.Generator,
) -> list[float]:
    """Approximate per-call knowledge-gradient scores on an uncertainty shortlist.

    The Monte Carlo draws come from `rng`; re-running with an independent `rng`
    measures how much of each score is sampling noise (see `kg_score_stability`).
    Pairs off the shortlist keep a score of -inf.
    """
    normals = rng.standard_normal((manifest.posterior_samples, surrogate.design.shape[1]))
    uniforms = rng.random((manifest.posterior_samples, len(surrogate.design)))
    # Fantasies of a queried pair are drawn from its real development-cell
    # predictive; the portfolio value they feed uses the declared objective.
    fantasy_source = surrogate.samples(surrogate.posterior, surrogate.known, normals, uniforms)
    baseline_samples = surrogate.portfolio_samples(
        manifest, surrogate.posterior, surrogate.known, normals, uniforms
    )
    _, baseline_value = greedy_portfolio(baseline_samples, manifest.portfolio_size)
    uncertainty = []
    pair_rows = []
    for candidate_id, context_id in available:
        rows = [
            surrogate.rows[(candidate_id, context_id, clause)]
            for clause in context_by_id[context_id].clauses
        ]
        pair_rows.append(rows)
        design = surrogate.design[rows]
        uncertainty.append(float(np.sum((design @ surrogate.posterior.covariance) * design)))
    # Explicit approximation: evaluate KG only on a bounded uncertainty shortlist.
    shortlist = sorted(range(len(available)), key=lambda index: (-uncertainty[index], index))[
        : manifest.query_shortlist
    ]
    scores = [-math.inf] * len(available)
    flattened = fantasy_source.reshape(manifest.posterior_samples, -1)
    for index in shortlist:
        values = []
        for fantasy in range(manifest.fantasy_samples):
            known = dict(surrogate.known)
            draw = fantasy % manifest.posterior_samples
            for row in pair_rows[index]:
                known[row] = bool(flattened[draw, row])
            posterior = surrogate.fit(known)
            samples = surrogate.portfolio_samples(manifest, posterior, known, normals, uniforms)
            _, value = greedy_portfolio(samples, manifest.portfolio_size)
            values.append(value)
        group = context_by_id[available[index][1]].group
        costs = surrogate.costs.get(group, [])
        predicted_cost = (
            max(1.0, float(np.mean(costs))) if costs else float(manifest.max_episode_calls)
        )
        scores[index] = (float(np.mean(values)) - baseline_value) / predicted_cost
    return scores


def _rank(values: FloatArray) -> FloatArray:
    """Average ranks, so Pearson on ranks is Spearman's correlation."""
    order = np.argsort(values, kind="stable")
    ranks = np.empty(len(values), dtype=np.float64)
    ranks[order] = np.arange(len(values), dtype=np.float64)
    _, inverse, counts = np.unique(values, return_inverse=True, return_counts=True)
    sums = np.zeros(len(counts))
    np.add.at(sums, inverse, ranks)
    return (sums / counts)[inverse]


def kg_score_stability(
    dataset: Dataset,
    observations: Sequence[Outcome],
    clean: dict[str, Outcome],
    manifest: Manifest,
    *,
    seeds: tuple[int, int] = (1, 2),
) -> dict[str, Any]:
    """Measure how reproducible KG scores are across independent Monte Carlo seeds.

    The audit (§3.4) notes that few fantasies and draws can make KG a near-random
    tie-breaker. This recomputes the shortlist scores under two seeds and reports
    their Pearson and Spearman correlation and whether the argmax agrees. A low
    correlation means KG is dominated by sampling noise on this panel, and a
    boundary bandit would do as well.
    """
    contexts = tuple(c for c in dataset.contexts if c.split == "development")
    context_by_id = {c.id: c for c in contexts}
    seen = {(o.candidate_id, o.context_id) for o in observations}
    available = [
        (candidate.id, context.id)
        for candidate in dataset.candidates
        for context in contexts
        if (candidate.id, context.id) not in seen
    ]
    if not available:
        raise ValueError("No unseen development pair remains to score")
    surrogate = Surrogate(dataset, observations, clean)
    first = kg_scores(
        surrogate, available, context_by_id, manifest, np.random.default_rng(seeds[0])
    )
    second = kg_scores(
        surrogate, available, context_by_id, manifest, np.random.default_rng(seeds[1])
    )
    # Compare only pairs both passes scored (the shared uncertainty shortlist).
    finite = [
        i for i in range(len(available)) if math.isfinite(first[i]) and math.isfinite(second[i])
    ]
    a = np.asarray([first[i] for i in finite], dtype=np.float64)
    b = np.asarray([second[i] for i in finite], dtype=np.float64)

    def pearson(x: FloatArray, y: FloatArray) -> float | None:
        if len(x) < 2 or float(x.std()) == 0 or float(y.std()) == 0:
            return None
        return float(np.corrcoef(x, y)[0, 1])

    return {
        "schema": "oracleaudit.kg-stability.v1",
        "method": manifest.method,
        "selection_objective": manifest.selection_objective,
        "fantasy_samples": manifest.fantasy_samples,
        "posterior_samples": manifest.posterior_samples,
        "available_pairs": len(available),
        "shortlist_compared": len(finite),
        "pearson": pearson(a, b),
        "spearman": pearson(_rank(a), _rank(b)) if len(finite) >= 2 else None,
        "argmax_agrees": bool(finite and int(np.argmax(a)) == int(np.argmax(b))),
        "interpretation": "Diagnostic only. Low correlation means KG scores are mostly Monte Carlo noise on this panel; prefer a boundary bandit or raise fantasy/posterior samples.",
    }
