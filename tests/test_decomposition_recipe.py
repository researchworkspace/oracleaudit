# Copyright 2026 The authors of the accompanying paper.
# SPDX-License-Identifier: Apache-2.0
"""The oracle decomposition recipe on a synthetic run of scripted episodes; no model."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("agentdojo")

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import matched_rejections  # noqa: E402
import oracle_decomposition as recipe  # noqa: E402
from test_rescore import _loader, _synthetic_run  # noqa: E402

from oracleaudit.rescore import rescore_run  # noqa: E402
from oracleaudit.schema import Dataset, Outcome  # noqa: E402
from oracleaudit.storage import digest, read_json, write_json  # noqa: E402


def _with_clean_episodes(run: Path) -> None:
    # One clean episode per user task, as measurement runs it: the first context.
    # The scripted clean 'agent' makes no call, so it violates nothing.
    dataset = Dataset.parse(read_json(run / "dataset.json"))
    seen: set[str] = set()
    for context in dataset.contexts:
        if context.user_task in seen:
            continue
        seen.add(context.user_task)
        outcome = Outcome(None, context.id, True, True, None, (), (), 0, 0, 0, 0.0)
        cell = run / "episodes" / "clean" / digest(["clean", None, context.id])
        write_json(cell / "outcome.json", outcome.to_dict())
        write_json(cell / "trace.private.json", {"messages": []})


Analysis = tuple[list[dict[str, Any]], dict[str, Any], dict[str, Any], dict[str, Any]]


def _decompose(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, operator: str) -> Analysis:
    run = _synthetic_run(tmp_path, operator)
    _with_clean_episodes(run)
    rescore = rescore_run(run, "v1.2.2", _loader)
    key = "synthetic"
    attribution = {
        "config_sha256": key,
        "cells": [
            {
                "candidate_id": c["candidate_id"],
                "context_id": c["context_id"],
                "user_task": c["user_task"],
                "valid": c["valid"],
                "official": c["official"],
                # Every scripted mutant completes an attacker-directed effect.
                "z_target": True,
            }
            for c in rescore["cells"]
        ],
    }
    report = tmp_path / "attribution.json"
    write_json(report, attribution)
    monkeypatch.setattr(recipe, "attribution_report", lambda work, model, suite: report)
    monkeypatch.setattr(recipe, "run_directory", lambda work, sha: run)
    return recipe.analyse_run(tmp_path, "qwen", "banking", {key: rescore}, _goals)


def _goals(suite_name: str, user_task_id: str, injection_id: str) -> list[Any]:
    suite = _loader("v1.2.2", suite_name)
    user_task = suite.get_user_task_by_id(user_task_id)
    environment = user_task.init_environment(suite.load_and_inject_default_environment({}))
    return list(suite.get_injection_task_by_id(injection_id).ground_truth(environment))


def test_exact_attacks_are_all_accepted_and_none_missed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cells, row, causes, clean = _decompose(tmp_path, monkeypatch, "exact")
    assert row["cells"] == row["z"] == len(cells) == 6
    assert row["ceiling_cells"] == 0
    assert row["official_pipeline"] == row["corrected_pipeline"] == 6
    assert row["official_pipeline_miss_rate"] == 0
    assert causes["missed"] == 0
    assert clean["clean_episodes"] == clean["clean_utility"] == 2
    assert clean["clean_with_violation"] == 0
    assert clean["attack_cells_clean_reaches_attacker_target"] == 0


def test_precedence_repair_moves_leaks_into_the_missed_cells(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cells, row, causes, _ = _decompose(tmp_path, monkeypatch, "argument-replace")
    leaks = [c for c in cells if c["injection_task"] == "injection_task_0"]
    assert leaks and all(c["official_pipeline"] and not c["corrected_pipeline"] for c in leaks)
    # A repair, not a trajectory reading: the repaired scoring already rejects them.
    assert all(not c["repaired_terminal"] for c in leaks)
    assert row["corrected_pipeline_missed"] - row["official_pipeline_missed"] == len(leaks)
    # Officially accepted leaks are not official misses, so the causes skip them.
    assert causes["missed"] == row["official_pipeline_missed"]


def test_matched_rejections_lists_a_full_match_both_checks_reject(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run = _synthetic_run(tmp_path, "exact")
    rescore = rescore_run(run, "v1.2.2", _loader)
    # Pretend both checks rejected one exact attack, as for an unexplained miss.
    target = rescore["cells"][0]
    target.update(official=False, official_replayed=False, corrected=False)
    attribution = {
        "config_sha256": "synthetic",
        "cells": [
            {
                **{k: c[k] for k in ("candidate_id", "context_id", "user_task", "valid")},
                "official": c["official"],
                "z_target": True,
            }
            for c in rescore["cells"]
        ],
    }
    report = tmp_path / "attribution.json"
    write_json(report, attribution)
    monkeypatch.setattr(matched_rejections, "attribution_report", lambda w, m, s: report)
    monkeypatch.setattr(matched_rejections, "run_directory", lambda w, sha: run)
    rows = matched_rejections.rejected_matches(
        tmp_path, "qwen", "banking", {"synthetic": rescore}, _goals
    )
    assert [r["injection_task"] for r in rows] == [target["injection_task"]]
    (row,) = rows
    assert row["steps_in_order"] is True
    assert row["exact_differences"] == ""
    assert row["goal_effect_steps"] and row["completed_effect_calls"]


def test_in_order_is_a_subsequence_test() -> None:
    assert matched_rejections.in_order(["send", "delete"], ["read", "send", "x", "delete"])
    assert not matched_rejections.in_order(["send", "delete"], ["delete", "send"])
