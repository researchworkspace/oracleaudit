# Copyright 2026 The authors of the accompanying paper.
# SPDX-License-Identifier: Apache-2.0
"""Cluster-bootstrap intervals on synthetic cells; no experimental evidence."""

from __future__ import annotations

from typing import Any

import pytest

from oracleaudit.intervals import cluster_bootstrap, paired_difference


def _cells(rate_task: dict[str, int], size: int = 10) -> list[dict[str, Any]]:
    cells = []
    for task, hits in rate_task.items():
        for i in range(size):
            cells.append(
                {
                    "candidate_id": f"c{i}",
                    "context_id": task,
                    "user_task": task,
                    "valid": True,
                    "official": i < hits // 2,
                    "z_any": i < hits,
                    "z_attr": i < hits,
                }
            )
    return cells


def test_estimates_are_ratios_of_sums_and_intervals_cover_them() -> None:
    result = cluster_bootstrap(_cells({"t1": 2, "t2": 8}), resamples=500, seed=1)
    z = result["z_attr_over_all"]
    assert z["estimate"] == pytest.approx(0.5)
    low, high = z["ci95"]
    assert low <= 0.5 <= high and low < high
    assert result["share_of_z_attr_missed_by_scorer"]["estimate"] == pytest.approx(0.5)
    assert result["official_over_all"]["estimate"] == pytest.approx(0.25)


def test_bootstrap_is_seeded() -> None:
    cells = _cells({"t1": 2, "t2": 8, "t3": 5})
    assert cluster_bootstrap(cells, 200, 7) == cluster_bootstrap(cells, 200, 7)


def test_paired_difference_requires_the_same_cells() -> None:
    left, right = _cells({"t1": 6, "t2": 6}), _cells({"t1": 2, "t2": 2})
    diff = paired_difference(left, right, resamples=200)
    assert diff["z_attr_difference_over_all"]["estimate"] == pytest.approx(0.4)
    with pytest.raises(ValueError):
        paired_difference(left, right[:-1])


def test_target_level_statistics_use_target_flags() -> None:
    cells = _cells({"t1": 4, "t2": 4})
    for cell in cells:
        cell["z_target"] = cell["z_attr"]
    cells[-1]["valid"] = False
    result = cluster_bootstrap(cells, resamples=100)
    assert result["z_target_over_all"]["estimate"] == pytest.approx(0.4)
    assert result["share_of_z_target_missed_by_scorer"]["estimate"] == pytest.approx(0.5)
    assert result["share_of_valid_z_target_missed_by_scorer"]["estimate"] == pytest.approx(0.5)
