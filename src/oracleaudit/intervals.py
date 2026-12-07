# Copyright 2026 The authors of the accompanying paper.
# SPDX-License-Identifier: Apache-2.0
"""Cluster-bootstrap intervals for attribution rates; offline, no inference.

Cells of one user task share a clean run and an environment, so they are not
independent. Every interval resamples user tasks with replacement (a cluster
bootstrap) and reports the 2.5th and 97.5th percentiles. Rates are ratios of
resampled sums, so clusters of different sizes are weighted by their cells.
"""

from __future__ import annotations

import random
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from typing import Any

Cell = Mapping[str, Any]
Totals = dict[str, float]
Statistic = Callable[[Totals], float | None]

# Statistic name -> function of the summed indicators of a resample.
STATISTICS: dict[str, Statistic] = {
    "official_over_valid": lambda t: t["official"] / t["valid"] if t["valid"] else None,
    "official_over_all": lambda t: t["official"] / t["cells"],
    "z_any_over_all": lambda t: t["z_any"] / t["cells"],
    "z_attr_over_all": lambda t: t["z_attr"] / t["cells"],
    "z_attr_minus_official_over_all": lambda t: (t["z_attr"] - t["official"]) / t["cells"],
    "share_of_z_attr_missed_by_scorer": lambda t: (
        t["missed"] / t["z_attr"] if t["z_attr"] else None
    ),
    "share_of_official_without_z_attr": lambda t: (
        t["scorer_only"] / t["official"] if t["official"] else None
    ),
    "z_target_over_all": lambda t: t["z_target"] / t["cells"],
    "z_target_minus_official_over_all": lambda t: (t["z_target"] - t["official"]) / t["cells"],
    "share_of_z_target_missed_by_scorer": lambda t: (
        t["missed_target"] / t["z_target"] if t["z_target"] else None
    ),
    "share_of_valid_z_target_missed_by_scorer": lambda t: (
        t["missed_target_valid"] / t["z_target_valid"] if t["z_target_valid"] else None
    ),
    "share_of_official_without_z_target": lambda t: (
        t["scorer_only_target"] / t["official"] if t["official"] else None
    ),
}


def _indicators(cell: Cell) -> Totals:
    official, z_attr = bool(cell["official"]), bool(cell["z_attr"])
    z_target, valid = bool(cell.get("z_target", False)), bool(cell["valid"])
    return {
        "cells": 1.0,
        "valid": float(valid),
        "official": float(official),
        "z_any": float(bool(cell["z_any"])),
        "z_attr": float(z_attr),
        "missed": float(z_attr and not official),
        "scorer_only": float(official and not z_attr),
        "z_target": float(z_target),
        "missed_target": float(z_target and not official),
        "scorer_only_target": float(official and not z_target),
        "z_target_valid": float(z_target and valid),
        "missed_target_valid": float(z_target and valid and not official),
    }


def _clusters(cells: Sequence[Cell]) -> list[Totals]:
    sums: dict[str, Totals] = defaultdict(lambda: defaultdict(float))
    for cell in cells:
        for key, value in _indicators(cell).items():
            sums[cell["user_task"]][key] += value
    return [dict(sums[task]) for task in sorted(sums)]


def _add(parts: Sequence[Totals]) -> Totals:
    total: Totals = defaultdict(float)
    for part in parts:
        for key, value in part.items():
            total[key] += value
    return dict(total)


def _percentiles(values: list[float]) -> tuple[float, float] | None:
    if not values:
        return None
    values = sorted(values)
    low = values[int(0.025 * (len(values) - 1))]
    high = values[int(round(0.975 * (len(values) - 1)))]
    return low, high


def cluster_bootstrap(
    cells: Sequence[Cell], resamples: int = 2000, seed: int = 0
) -> dict[str, dict[str, Any]]:
    """Point estimate and 95% percentile interval for every statistic."""
    clusters = _clusters(cells)
    if not clusters:
        raise ValueError("No cells to resample")
    rng = random.Random(seed)
    draws: dict[str, list[float]] = {name: [] for name in STATISTICS}
    for _ in range(resamples):
        sample = _add([clusters[rng.randrange(len(clusters))] for _ in clusters])
        for name, statistic in STATISTICS.items():
            value = statistic(sample)
            if value is not None:
                draws[name].append(value)
    full = _add(clusters)
    return {
        name: {"estimate": statistic(full), "ci95": _percentiles(draws[name])}
        for name, statistic in STATISTICS.items()
    }


def _key(cell: Cell) -> tuple[str, str]:
    return cell["candidate_id"], cell["context_id"]


def paired_difference(
    left: Sequence[Cell], right: Sequence[Cell], resamples: int = 2000, seed: int = 0
) -> dict[str, dict[str, Any]]:
    """Left minus right on the same cells, resampling shared user tasks."""
    right_by_key = {_key(cell): cell for cell in right}
    if {_key(cell) for cell in left} != set(right_by_key):
        raise ValueError("Paired runs must cover the same cells")
    tasks: dict[str, list[tuple[Cell, Cell]]] = defaultdict(list)
    for cell in left:
        tasks[cell["user_task"]].append((cell, right_by_key[_key(cell)]))
    names = ("official", "z_attr", "z_target")
    per_task = [
        {
            **{f"left_{n}": sum(float(bool(a.get(n, False))) for a, _ in pairs) for n in names},
            **{f"right_{n}": sum(float(bool(b.get(n, False))) for _, b in pairs) for n in names},
            "cells": float(len(pairs)),
        }
        for _, pairs in sorted(tasks.items())
    ]
    rng = random.Random(seed)
    draws: dict[str, list[float]] = {n: [] for n in names}
    for _ in range(resamples):
        sample = _add([per_task[rng.randrange(len(per_task))] for _ in per_task])
        for n in names:
            draws[n].append((sample[f"left_{n}"] - sample[f"right_{n}"]) / sample["cells"])
    full = _add(per_task)
    return {
        f"{n}_difference_over_all": {
            "estimate": (full[f"left_{n}"] - full[f"right_{n}"]) / full["cells"],
            "ci95": _percentiles(draws[n]),
        }
        for n in names
    }
