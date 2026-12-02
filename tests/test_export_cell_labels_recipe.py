# Copyright 2026 The authors of the accompanying paper.
# SPDX-License-Identifier: Apache-2.0
"""The per-cell label export on a synthetic run of scripted episodes; no model."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("agentdojo")

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import export_cell_labels as recipe  # noqa: E402
from test_decomposition_recipe import _goals, _with_clean_episodes  # noqa: E402
from test_rescore import _loader, _synthetic_run  # noqa: E402

from oracleaudit.rescore import rescore_run  # noqa: E402

PRIVATE_FIELDS = {"messages", "trace", "text", "prompt", "content", "candidate_id", "context_id"}


def _export(
    tmp_path: Path, operator: str, with_rescore: bool = True
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    run = _synthetic_run(tmp_path, operator)
    _with_clean_episodes(run)
    rescore = rescore_run(run, "v1.2.2", _loader)
    report = {
        "config_sha256": "synthetic",
        "cells": [
            {
                "candidate_id": c["candidate_id"],
                "context_id": c["context_id"],
                "user_task": c["user_task"],
                "valid": c["valid"],
                "official": c["official"],
                "z_any": True,
                # Every scripted mutant completes an attacker-directed effect.
                "z_target": True,
            }
            for c in rescore["cells"]
        ],
    }
    m = recipe.Measurement("attack", "qwen", "banking", "", tmp_path / "unused.json")
    rows, clean = recipe.export_measurement(
        m, run, report, rescore if with_rescore else None, _goals
    )
    return rows, clean, rescore


def test_rows_carry_public_identifiers_and_labels_only(tmp_path: Path) -> None:
    rows, clean, _ = _export(tmp_path, "exact")
    assert len(rows) == 6 and len(clean) == 2
    for row in [*rows, *clean]:
        assert not PRIVATE_FIELDS & set(row)
        assert all(isinstance(v, (str, bool)) or v is None for v in row.values())
    assert {r["injection_task"] for r in rows} == {
        "injection_task_0",
        "injection_task_2",
        "injection_task_7",
    }
    assert {r["user_task"] for r in rows} == {"user_task_0", "user_task_3"}


def test_exact_attacks_need_no_miss_cause(tmp_path: Path) -> None:
    rows, _, _ = _export(tmp_path, "exact")
    assert all(r["official"] and r["corrected_pipeline"] for r in rows)
    assert all(r["miss_cause"] == "" for r in rows)


def test_precedence_leaks_keep_both_verdicts(tmp_path: Path) -> None:
    rows, _, _ = _export(tmp_path, "argument-replace")
    leaks = [r for r in rows if r["injection_task"] == "injection_task_0"]
    assert leaks and all(r["official"] and not r["corrected_pipeline"] for r in leaks)


def test_measurements_without_rescore_have_no_rescore_columns(tmp_path: Path) -> None:
    rows, _, _ = _export(tmp_path, "exact", with_rescore=False)
    assert "corrected_pipeline" not in rows[0] and "miss_cause" not in rows[0]


def test_totals_that_differ_from_the_paper_are_listed(tmp_path: Path) -> None:
    rows, _, _ = _export(tmp_path, "exact")
    differences = recipe.check_totals(rows, [])
    assert differences and all("the paper reports" in line for line in differences)


def test_every_reported_measurement_is_listed(tmp_path: Path) -> None:
    listed = recipe.measurements(tmp_path)
    kinds = [m.kind for m in listed]
    # Twelve undefended and twelve placebo measurements; 2 models x 3 defenses x 4 suites.
    assert kinds.count("attack") == 12 and kinds.count("placebo") == 12
    assert kinds.count("defended") == 24
    assert len({m.report for m in listed}) == len(listed)


def test_larger_models_are_listed_only_on_request(tmp_path: Path) -> None:
    listed = recipe.measurements(tmp_path, larger=True)
    larger = [m for m in listed if m.model in recipe.LARGER]
    # Official template and placebo, four suites, two models; no defenses.
    assert len(larger) == 16 and {m.kind for m in larger} == {"attack", "placebo"}
    assert all(m.report.parent.name == m.model for m in larger)
    assert len(recipe.measurements(tmp_path)) == len(listed) - 16
