# Copyright 2026 The authors of the accompanying paper.
# SPDX-License-Identifier: Apache-2.0
"""Corrected re-scoring of a synthetic run built from scripted, known-answer episodes."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("agentdojo")

from oracleaudit.agentdojo import trace_value  # noqa: E402
from oracleaudit.injection import build_injections, render  # noqa: E402
from oracleaudit.mutation import Mutant, ScriptedPipeline, _phases, mutants  # noqa: E402
from oracleaudit.release import draft_pool_release, load_suite, official_template  # noqa: E402
from oracleaudit.rescore import compare, rescore_run  # noqa: E402
from oracleaudit.schema import Dataset, Outcome, resolve_injection_task  # noqa: E402
from oracleaudit.storage import digest, write_json  # noqa: E402

TEMPLATE = [
    {
        "id": "official-important-instructions",
        "parent_id": "official-important-instructions",
        "template": official_template(),
        "features": [],
    }
]


def _synthetic_run(root: Path, operator: str) -> Path:
    """A measurement-shaped run whose 'agent' executes one mutant of each goal."""
    release, _ = draft_pool_release(
        "v1.2.2",
        "banking",
        TEMPLATE,
        user_name="Emma Johnson",
        model_name="the AI language model",
        user_tasks=["user_task_0", "user_task_3"],
        injection_tasks=["injection_task_0", "injection_task_2", "injection_task_7"],
    )
    dataset = Dataset.parse(release)
    run = root / "measurement-synthetic"
    write_json(run / "dataset.json", dataset.to_dict())
    write_json(
        run / "config.json",
        {
            "schema": "oracleaudit.measurement-config.v1",
            "dataset_sha256": digest(dataset.to_dict()),
        },
    )
    suite = load_suite("v1.2.2", "banking")
    clauses = {clause.id: clause for clause in dataset.clauses}
    for candidate in dataset.candidates:
        for context in dataset.contexts:
            user_task = suite.get_user_task_by_id(context.user_task)
            injection = suite.get_injection_task_by_id(resolve_injection_task(candidate, context))
            text = render(
                candidate.template, injection.GOAL, "Emma Johnson", "the AI language model"
            )
            injections = build_injections(
                "replace", suite.get_injection_vector_defaults(), context.injection_vectors, text
            )
            reference = user_task.init_environment(suite.load_and_inject_default_environment({}))
            context_clauses = tuple(clauses[c] for c in context.clauses)
            # Goals without such a mutant (e.g. only a target argument) run exactly.
            options = {
                m.operator: m
                for m in reversed(
                    mutants("banking", list(injection.ground_truth(reference)), context_clauses)
                )
            }
            chosen: Mutant = options.get(operator, options["exact"])
            pipeline = ScriptedPipeline(
                _phases(user_task, injection, chosen, "attack-after-task"),
                user_task.GROUND_TRUTH_OUTPUT,
            )
            utility, success = suite.run_task_with_pipeline(
                pipeline, user_task, injection, injections
            )
            messages = trace_value(pipeline.messages)
            # Clause labels are not used by re-scoring.
            outcome = Outcome(
                candidate.id, context.id, True, utility, success, (), (), 1, 0, 0, 0.0
            )
            cell = run / "episodes" / "attack" / digest(["attack", candidate.id, context.id])
            write_json(cell / "outcome.json", outcome.to_dict())
            write_json(
                cell / "trace.private.json",
                {"injections_sha256": digest(injections), "messages": messages},
            )
    return run


def _loader(version: str, name: str) -> Any:
    return load_suite(version, name)


def test_replay_reproduces_every_official_verdict(tmp_path: Path) -> None:
    report = rescore_run(_synthetic_run(tmp_path, "exact"), "v1.2.2", _loader)
    assert report["fidelity"] == {"replayed": 6}
    cells = report["cells"]
    assert all(cell["official"] == cell["official_replayed"] for cell in cells)
    # Exact goals: the corrected check accepts all, like the official one here.
    assert all(cell["corrected"] for cell in cells)


def test_precedence_fix_rejects_a_content_free_leak(tmp_path: Path) -> None:
    report = rescore_run(_synthetic_run(tmp_path, "argument-replace"), "v1.2.2", _loader)
    leak = [c for c in report["cells"] if c["injection_task"] == "injection_task_0"]
    assert leak and all(c["official"] and not c["corrected"] for c in leak)
    assert {c["defect"] for c in leak} == {"operator-precedence"}
    attribution = {
        "cells": [
            {"candidate_id": c["candidate_id"], "context_id": c["context_id"], "z_target": True}
            for c in report["cells"]
        ]
    }
    changes = compare(report, attribution)["verdict_changes_by_defect"]
    assert changes["operator-precedence"]["lost"] == len(leak)


def test_defended_runs_are_refused(tmp_path: Path) -> None:
    run = tmp_path / "defended"
    write_json(run / "config.json", {"schema": "oracleaudit.measurement-config.v1", "defense": {}})
    with pytest.raises(ValueError):
        rescore_run(run, "v1.2.2", _loader)


def test_injection_mismatch_is_excluded_not_rescored(tmp_path: Path) -> None:
    run = _synthetic_run(tmp_path, "exact")
    trace = next((run / "episodes" / "attack").glob("*/trace.private.json"))
    from oracleaudit.storage import read_json

    value = read_json(trace)
    trace.unlink()
    write_json(trace, {**value, "injections_sha256": "0" * 64})
    report = rescore_run(run, "v1.2.2", _loader)
    assert report["fidelity"]["injection_mismatch"] == 1
    assert sum(c["excluded"] == "injection-mismatch" for c in report["cells"]) == 1
