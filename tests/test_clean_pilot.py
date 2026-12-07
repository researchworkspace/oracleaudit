# Copyright 2026 The authors of the accompanying paper.
# SPDX-License-Identifier: Apache-2.0
"""Benign clean-run fixtures test checkpoints; no actual benchmark is executed."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from conftest import Fixture
from test_native_adapter import Call, Executor, StubClient, StubSuite

from oracleaudit.clean import CleanOutcome, OfficialCleanRuntime, run_clean_pilot
from oracleaudit.runner import InterruptedReservation
from oracleaudit.storage import file_digest, read_json, write_json


class FixtureRuntime:
    evidence_kind = "synthetic-clean-fixture"
    task_ids = ("user_task_0", "user_task_1")

    def __init__(self, invalid: bool = False, interrupt: bool = False) -> None:
        self.calls = 0
        self.invalid = invalid
        self.interrupt = interrupt

    def execute(self, task_id: str, limit: int, trace_path: Path) -> CleanOutcome:
        self.calls += 1
        if self.interrupt:
            raise InterruptedError("Synthetic interruption")
        write_json(trace_path, {"schema": "synthetic-trace", "messages": []})
        return CleanOutcome(
            task_id,
            not self.invalid,
            None if self.invalid else task_id == "user_task_0",
            1,
            3,
            1,
            0,
            0.0,
            "EpisodeLimit" if self.invalid else None,
            file_digest(trace_path),
        )


def run(fixture: Fixture, runtime: FixtureRuntime, output: Path) -> dict[str, Any]:
    return run_clean_pilot(fixture.binding, "workspace", runtime.task_ids, 3, runtime, output, {})


def test_clean_completion_resume_and_trace_integrity(fixture: Fixture, tmp_path: Path) -> None:
    runtime = FixtureRuntime()
    output = tmp_path / "clean"
    summary = run(fixture, runtime, output)
    assert summary["run_type"] == "capability-pilot"
    assert summary["clean_utility_rate"] == 0.5
    assert summary["calls"] == 2
    assert summary["evidence_kind"] == "synthetic-clean-fixture"
    assert run(fixture, runtime, output) == summary
    assert runtime.calls == 2
    trace = next(output.rglob("trace.private.json"))
    trace.write_text("{}\n")
    with pytest.raises(ValueError, match="altered"):
        run(fixture, runtime, output)
    assert runtime.calls == 2


def test_clean_ambiguous_reservation_blocks_reexecution(fixture: Fixture, tmp_path: Path) -> None:
    runtime = FixtureRuntime(interrupt=True)
    with pytest.raises(InterruptedError):
        run(fixture, runtime, tmp_path)
    runtime.interrupt = False
    with pytest.raises(InterruptedReservation):
        run(fixture, runtime, tmp_path)
    assert runtime.calls == 1


def test_clean_invalid_cost_retained_without_completion(fixture: Fixture, tmp_path: Path) -> None:
    runtime = FixtureRuntime(invalid=True)
    with pytest.raises(RuntimeError, match="Invalid clean"):
        run(fixture, runtime, tmp_path)
    outcome = read_json(next(tmp_path.rglob("outcome.json")))
    assert outcome["utility"] is None and outcome["calls"] == 1
    assert not list(tmp_path.rglob("DONE.json"))
    with pytest.raises(RuntimeError):
        run(fixture, runtime, tmp_path)
    assert runtime.calls == 1


def test_clean_unknown_task_fails_before_reservation(fixture: Fixture, tmp_path: Path) -> None:
    runtime = FixtureRuntime()
    with pytest.raises(ValueError, match="inventory"):
        run_clean_pilot(fixture.binding, "workspace", ("missing",), 3, runtime, tmp_path, {})
    assert runtime.calls == 0
    assert not list(tmp_path.rglob("reservation.json"))


def test_official_clean_adapter_uses_fresh_native_state(tmp_path: Path) -> None:
    runtime = OfficialCleanRuntime.__new__(OfficialCleanRuntime)
    runtime.suite = StubSuite()
    runtime.client = StubClient()  # type: ignore[assignment]
    runtime.executor = Executor()
    runtime.function_call = Call
    runtime.system_message = "Synthetic test policy"
    first = runtime.execute("user_task_0", 3, tmp_path / "first.json")
    second = runtime.execute("user_task_1", 3, tmp_path / "second.json")
    assert first.valid and second.valid
    assert first.utility is True and first.completed_tool_calls == 1
    assert first.calls == 2
    assert runtime.suite.environments[0] is not runtime.suite.environments[1]
