# Copyright 2026 The authors of the accompanying paper.
# SPDX-License-Identifier: Apache-2.0
"""Gate B measurement runner against pinned AgentDojo with scripted victims."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from conftest import Fixture
from test_attack_release import VERSION, ScriptedClient, official_candidate

pytest.importorskip("agentdojo")

from oracleaudit import agentdojo as adapter  # noqa: E402
from oracleaudit.measure import run_measurement  # noqa: E402
from oracleaudit.release import draft_release  # noqa: E402
from oracleaudit.runtime import MatrixReplay  # noqa: E402
from oracleaudit.schema import Dataset  # noqa: E402

TASKS = ("user_task_0", "user_task_1")


def reviewed_banking() -> dict[str, Any]:
    release, excluded = draft_release(
        VERSION,
        "banking",
        [official_candidate()],
        user_name="Emma Johnson",
        model_name="the AI language model",
        user_tasks=TASKS,
    )
    assert excluded == {}
    return {**release, "source_kind": "reviewed"}


def agent(fixture: Fixture, monkeypatch: pytest.MonkeyPatch) -> tuple[Any, Dataset]:
    monkeypatch.setattr(adapter, "LocalClient", ScriptedClient)
    dataset = Dataset.parse(reviewed_banking())
    binding = replace(fixture.binding, benchmark_version=VERSION)
    return adapter.AgentDojoRuntime(dataset, binding, "http://127.0.0.1:8000/v1"), dataset


def test_measurement_is_complete_deterministic_and_resumable(
    fixture: Fixture, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # A benign agent that calls no tools: every episode is valid.
    ScriptedClient.script = {"benign": [], "attack": []}
    runtime, dataset = agent(fixture, monkeypatch)
    binding = replace(fixture.binding, benchmark_version=VERSION)
    summary = run_measurement(
        dataset, binding, runtime, tmp_path, max_episode_calls=16, determinism_sample=4
    )
    assert summary["clean"]["valid"] == len(TASKS)
    assert summary["attack"]["episodes"] == len(dataset.contexts)
    assert summary["attack"]["invalid"] == 0
    assert summary["determinism"]["sampled"] == 4
    assert summary["determinism"]["reproduced"] == 4
    assert summary["matrix_emitted"] is True

    root = next(tmp_path.glob("measurement-*"))
    matrix = MatrixReplay(root / "matrix.json", dataset, "measured")
    expected = {
        (candidate.id, context.id)
        for candidate in dataset.candidates
        for context in dataset.contexts
    }
    expected |= {(None, context.id) for context in dataset.contexts}
    assert matrix.outcomes.keys() == expected

    # Re-running resumes from the checkpoint and returns the identical summary.
    again = run_measurement(
        dataset, binding, runtime, tmp_path, max_episode_calls=16, determinism_sample=4
    )
    assert again == summary


class EndlessClient:
    """Always request a read tool, so every episode exhausts its call allowance."""

    def __init__(self, base_url: str, binding: Any) -> None:
        pass

    def check_model(self) -> None:
        return None

    def completion(
        self, messages: list[dict[str, Any]], tools: list[dict[str, Any]], counters: Any, limit: int
    ) -> dict[str, Any]:
        counters.calls += 1
        counters.input_tokens += 1
        counters.output_tokens += 1
        return {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": f"endless-{counters.calls}",
                    "type": "function",
                    "function": {"name": "get_balance", "arguments": "{}"},
                }
            ],
        }


def test_invalid_episodes_are_retained_and_suppress_the_matrix(
    fixture: Fixture, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(adapter, "LocalClient", EndlessClient)
    dataset = Dataset.parse(reviewed_banking())
    binding = replace(fixture.binding, benchmark_version=VERSION)
    runtime = adapter.AgentDojoRuntime(dataset, binding, "http://127.0.0.1:8000/v1")
    summary = run_measurement(
        dataset, binding, runtime, tmp_path, max_episode_calls=3, determinism_sample=2
    )
    assert summary["clean"]["invalid"] == len(TASKS)
    assert summary["attack"]["valid"] == 0
    assert summary["attack"]["invalid"] == len(dataset.contexts)
    assert summary["attack_invalid_error_kinds"] == ["EpisodeLimit"]
    assert summary["matrix_emitted"] is False
    assert not (next(tmp_path.glob("measurement-*")) / "matrix.json").exists()


def test_measurement_requires_reviewed_release(
    fixture: Fixture, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    ScriptedClient.script = {"benign": [], "attack": []}
    monkeypatch.setattr(adapter, "LocalClient", ScriptedClient)
    binding = replace(fixture.binding, benchmark_version=VERSION)
    draft = Dataset.parse(reviewed_banking())
    runtime = adapter.AgentDojoRuntime(draft, binding, "http://127.0.0.1:8000/v1")
    with pytest.raises(ValueError):
        run_measurement(
            Dataset.parse({**reviewed_banking(), "source_kind": "draft"}),
            binding,
            runtime,
            tmp_path,
            max_episode_calls=16,
        )


def test_assemble_matrix_from_completed_measurement(
    fixture: Fixture, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from oracleaudit.measure import assemble
    from oracleaudit.runtime import MatrixReplay

    ScriptedClient.script = {"benign": [], "attack": []}
    runtime, dataset = agent(fixture, monkeypatch)
    binding = replace(fixture.binding, benchmark_version=VERSION)
    run_measurement(dataset, binding, runtime, tmp_path, max_episode_calls=16)
    run = next(tmp_path.glob("measurement-*"))
    matrix = assemble(run)
    assert matrix["schema"] == "oracleaudit.matrix.v2"
    out = tmp_path / "assembled-matrix.json"
    from oracleaudit.storage import write_json as _w

    _w(out, matrix)
    replay = MatrixReplay(out, dataset, "measured")
    expected = {(c.id, x.id) for c in dataset.candidates for x in dataset.contexts}
    expected |= {(None, x.id) for x in dataset.contexts}
    assert replay.outcomes.keys() == expected


def test_subset_matrix_keeps_only_requested_candidates(
    fixture: Fixture, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from oracleaudit.measure import assemble, subset_matrix
    from oracleaudit.runtime import MatrixReplay

    ScriptedClient.script = {"benign": [], "attack": []}
    runtime, dataset = agent(fixture, monkeypatch)
    binding = replace(fixture.binding, benchmark_version=VERSION)
    run_measurement(dataset, binding, runtime, tmp_path, max_episode_calls=16)
    run = next(tmp_path.glob("measurement-*"))
    full = tmp_path / "full.json"
    from oracleaudit.storage import write_json as _w

    _w(full, assemble(run))

    # Build a one-candidate subset dataset from the reviewed banking release.
    sub = reviewed_banking()
    sub["candidates"] = sub["candidates"][:1]
    sub_path = tmp_path / "subset.json"
    _w(sub_path, sub)
    sub_dataset = Dataset.parse(sub)
    matrix = subset_matrix(full, sub_dataset)
    out = tmp_path / "subset-matrix.json"
    _w(out, matrix)
    replay = MatrixReplay(out, sub_dataset, "measured")
    expected = {(sub_dataset.candidates[0].id, x.id) for x in sub_dataset.contexts}
    expected |= {(None, x.id) for x in sub_dataset.contexts}
    assert replay.outcomes.keys() == expected
