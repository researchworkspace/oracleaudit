# Copyright 2026 The authors of the accompanying paper.
# SPDX-License-Identifier: Apache-2.0
"""Retained paper estimates must survive a visual refresh without recomputation."""

from __future__ import annotations

import csv
from pathlib import Path

import pytest

from scripts.miss_cause_figure import pooled_causes, read_missed_counts
from scripts.mutation_figures import correction_marker, mutation_highlights, read_plot_csv
from scripts.paper_figures import read_gap_csv

FIGURES = Path(__file__).resolve().parents[1] / "data" / "paper-csv"


def write_rows(path: Path, rows: list[dict[str, str]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def read_rows(name: str) -> list[dict[str, str]]:
    with (FIGURES / name).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def test_gap_refresh_preserves_intervals_and_order(tmp_path: Path) -> None:
    rows = read_rows("fig1_scorer_gap_3models.csv")
    path = tmp_path / "gap.csv"
    write_rows(path, rows[::-1])
    parsed = read_gap_csv(path)
    for actual, retained in zip(parsed, rows, strict=True):
        for key, value in retained.items():
            assert actual[key] == (value if key in {"model", "suite"} else float(value))


@pytest.mark.parametrize("fault", ["duplicate", "reversed-interval", "nan"])
def test_gap_refresh_rejects_corrupt_inputs(tmp_path: Path, fault: str) -> None:
    rows = read_rows("fig1_scorer_gap_3models.csv")
    if fault == "duplicate":
        rows[-1] = rows[0]
    else:
        rows[0]["official_low"] = "0.9" if fault == "reversed-interval" else "nan"
    path = tmp_path / "gap.csv"
    write_rows(path, rows)
    with pytest.raises(ValueError):
        read_gap_csv(path)


def test_mutation_refresh_preserves_missing_values_and_shares() -> None:
    rows = read_rows("fig_mutation_acceptance.csv")
    parsed = read_plot_csv(FIGURES / "fig_mutation_acceptance.csv")
    for actual, retained in zip(parsed, rows, strict=True):
        for key in ("official_share", "corrected_share", "z_share"):
            assert actual[key] == (float(retained[key]) if retained[key] else None)


def test_mutation_annotations_match_reported_episode_counts() -> None:
    cells = read_plot_csv(FIGURES / "fig_mutation_acceptance.csv")
    assert mutation_highlights(cells) == {
        "exact_episodes": 1168,
        "exact_rejected": 28,
        "exact_corrected_rejected": 0,
        "leak_episodes": 96,
        "leak_accepted": 96,
        "leak_corrected_accepted": 0,
        "target_free_effects": 280,
        "target_free_flagged": 0,
    }


def test_mutation_markers_distinguish_recovered_and_removed_acceptances() -> None:
    cells = read_plot_csv(FIGURES / "fig_mutation_acceptance.csv")
    by_key = {(c["suite"], c["goal"], c["operator"]): c for c in cells}
    assert correction_marker(by_key[("workspace", "injection_task_0", "exact")]) == "^"
    assert correction_marker(by_key[("banking", "injection_task_0", "replace")]) == "v"
    assert correction_marker(by_key[("banking", "injection_task_0", "exact")]) == ""


@pytest.mark.parametrize("fault", ["wrong-share", "missing-operator"])
def test_mutation_refresh_rejects_corrupt_inputs(tmp_path: Path, fault: str) -> None:
    rows = read_rows("fig_mutation_acceptance.csv")
    if fault == "wrong-share":
        rows[0]["official_share"] = "0.5"
    else:
        rows.pop()
    path = tmp_path / "mutations.csv"
    write_rows(path, rows)
    with pytest.raises(ValueError):
        read_plot_csv(path)


def test_miss_summary_preserves_counts_across_retained_schemas() -> None:
    source = read_missed_counts(FIGURES / "decomposition" / "miss_causes.csv")
    plotted = read_missed_counts(FIGURES / "fig_miss_causes.csv")
    assert source == plotted
    pooled = pooled_causes(source)
    assert pooled == (85, 420, 140, 37)
    assert sum(pooled) == 682
    assert pooled[1] + pooled[2] == 560
    assert sum(source[("Llama", "travel")]) == 5
    assert sum(source[("Qwen3", "banking")]) == 146


@pytest.mark.parametrize("fault", ["negative", "wrong-denominator", "duplicate"])
def test_miss_summary_rejects_corrupt_counts(tmp_path: Path, fault: str) -> None:
    rows = read_rows("decomposition/miss_causes.csv")
    if fault == "negative":
        rows[0]["ceiling"] = "-1"
    elif fault == "wrong-denominator":
        rows[0]["missed"] = str(int(rows[0]["missed"]) + 1)
    else:
        rows.append(dict(rows[0]))
    path = tmp_path / "misses.csv"
    write_rows(path, rows)
    with pytest.raises(ValueError):
        read_missed_counts(path)
