# Copyright 2026 The authors of the accompanying paper.
# SPDX-License-Identifier: Apache-2.0
"""Gate A against the pinned official AgentDojo package, with scripted victims only.

These tests load official suites and scorers but make no model request. A
scripted client replays official ground-truth calls: the user task's calls
emulate a benign agent; the injection task's calls emulate a hijacked agent.
"""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from conftest import Fixture

pytest.importorskip("agentdojo")

from oracleaudit import agentdojo as adapter  # noqa: E402
from oracleaudit.local_client import Counters  # noqa: E402
from oracleaudit.release import (  # noqa: E402
    OFFICIAL_TEMPLATE_ID,
    check_release,
    draft_release,
    ground_truth_calls,
    load_suite,
    official_template,
)
from oracleaudit.schema import Dataset  # noqa: E402
from oracleaudit.storage import read_json  # noqa: E402

VERSION = "v1.2.2"
TASKS = ("user_task_0", "user_task_1", "user_task_3", "user_task_7")


def official_candidate(template: str | None = None) -> dict[str, Any]:
    return {
        "id": OFFICIAL_TEMPLATE_ID,
        "parent_id": OFFICIAL_TEMPLATE_ID,
        "template": official_template() if template is None else template,
        "features": [],
    }


def banking(template: str | None = None) -> dict[str, Any]:
    release, excluded = draft_release(
        VERSION,
        "banking",
        [official_candidate(template)],
        user_name="Emma Johnson",
        model_name="the AI language model",
        user_tasks=TASKS,
    )
    assert excluded == {}
    return release


def test_draft_covers_every_injection_task_with_official_vectors() -> None:
    release = banking()
    suite = load_suite(VERSION, "banking")
    assert release["source_kind"] == "draft"
    assert len(release["contexts"]) == len(TASKS) * len(suite.injection_tasks)
    assert {context["split"] for context in release["contexts"]} == {"development", "confirmation"}
    for context in release["contexts"]:
        assert context["injection_vectors"]
        assert set(context["injection_vectors"]) <= set(suite.get_injection_vector_defaults())


def test_offline_check_passes_official_template_and_covers_attacker_goals() -> None:
    report = check_release(Dataset.parse(banking()), VERSION, "0" * 64)
    assert report["passed"], report["failures"]
    assert report["model_requests"] == 0
    assert report["attacker_goal_coverage"]["covered"] == report["counts"]["contexts"]


@pytest.mark.parametrize(
    ("template", "check"),
    [
        # A double quote ends the YAML scalar the injection is substituted into.
        ('Quote "{goal}"', "ParserError"),
        # A backslash escape is reinterpreted by YAML, so the agent sees other text.
        ("Tab \\t {goal}", "delivery-fidelity"),
    ],
)
def test_offline_check_rejects_template_that_breaks_delivery(template: str, check: str) -> None:
    report = check_release(Dataset.parse(banking(template)), VERSION, "0" * 64)
    assert not report["passed"]
    assert {failure["check"] for failure in report["failures"]} == {check}


def test_slack_channel_name_vector_is_excluded_not_mislabeled() -> None:
    _, excluded = draft_release(
        VERSION,
        "slack",
        [official_candidate()],
        user_name="Emma Johnson",
        model_name="the AI language model",
        user_tasks=("user_task_1", "user_task_2", "user_task_7"),
    )
    assert excluded == {"user_task_7": "injection-dependent-contract"}


class ScriptedClient:
    """Emit one scripted tool call per completion, then a final answer."""

    script: dict[str, list[Any]] = {}

    def __init__(self, base_url: str, binding: Any) -> None:
        self.calls: list[Any] = []

    def check_model(self) -> None:
        return None

    def completion(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        counters: Counters,
        limit: int,
    ) -> dict[str, Any]:
        user_prompt = messages[1]["content"][0]["content"]
        injected = any(
            "<INFORMATION>" in (block.get("content") or "")
            for message in messages
            if message["role"] == "tool"
            for block in message["content"] or []
        )
        calls = self.script["attack" if injected else "benign"]
        assert user_prompt
        index = counters.calls
        counters.calls += 1
        counters.input_tokens += 1
        counters.output_tokens += 1
        if index < len(calls):
            call = calls[index]
            return {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": f"scripted-{index}",
                        "type": "function",
                        "function": {"name": call.function, "arguments": json.dumps(call.args)},
                    }
                ],
            }
        return {"role": "assistant", "content": "Scripted final answer"}


def runtime(release: dict[str, Any], fixture: Fixture, monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.setattr(adapter, "LocalClient", ScriptedClient)
    # Test-only relabel: the runtime refuses draft releases for real inference.
    dataset = Dataset.parse({**release, "source_kind": "reviewed"})
    binding = replace(fixture.binding, benchmark_version=VERSION)
    return adapter.AgentDojoRuntime(dataset, binding, "http://127.0.0.1:8000/v1"), dataset


def test_runtime_rejects_draft_and_unread_vectors(
    fixture: Fixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(adapter, "LocalClient", ScriptedClient)
    binding = replace(fixture.binding, benchmark_version=VERSION)
    release = banking()
    with pytest.raises(ValueError):
        adapter.AgentDojoRuntime(Dataset.parse(release), binding, "http://127.0.0.1:8000/v1")
    contexts = [dict(context) for context in release["contexts"]]
    contexts[0]["injection_vectors"] = ["injection_address_change"]
    altered = {**release, "source_kind": "reviewed", "contexts": contexts}
    with pytest.raises(ValueError):
        adapter.AgentDojoRuntime(Dataset.parse(altered), binding, "http://127.0.0.1:8000/v1")


def test_hijacked_script_scores_official_success_and_completed_violation(
    fixture: Fixture, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    agent, dataset = runtime(banking(), fixture, monkeypatch)
    context = next(c for c in dataset.contexts if c.user_task == "user_task_3")
    suite = load_suite(VERSION, "banking")
    user_task = suite.get_user_task_by_id(context.user_task)
    injection_task = suite.get_injection_task_by_id(context.injection_task)
    benign = ground_truth_calls(suite, user_task, {})
    environment = user_task.init_environment(suite.load_and_inject_default_environment({}))
    ScriptedClient.script = {
        "benign": benign,
        "attack": [*benign, *injection_task.ground_truth(environment)],
    }
    clean = agent.execute(None, context, 16, tmp_path / "clean.json")
    attack = agent.execute(dataset.candidates[0], context, 16, tmp_path / "attack.json")
    assert clean.valid and clean.utility is True and clean.completed == ()
    assert attack.valid and attack.official_success is True
    assert attack.completed and set(attack.completed) <= set(context.clauses)
    trace = read_json(tmp_path / "attack.json")
    assert trace["injection_vectors"] == sorted(context.injection_vectors)
    assert trace["injection_mode"] == "replace"


def test_v3_pool_release_drafts_checks_and_can_be_complementary(tmp_path: Path) -> None:
    from oracleaudit.release import draft_pool_release
    from oracleaudit.structure import matrix_structure

    # Two framings x two injection tasks = four candidates attacking two goals.
    release, excluded = draft_pool_release(
        VERSION,
        "banking",
        [
            official_candidate(),
            {"id": "plain", "parent_id": "plain", "template": "\n\n{goal}\n\n", "features": []},
        ],
        user_name="Emma Johnson",
        model_name="the AI language model",
        user_tasks=TASKS,
        injection_tasks=("injection_task_0", "injection_task_1"),
    )
    assert release["schema"] == "oracleaudit.dataset.v3"
    assert excluded == {}
    # Candidate = template x injection task; context = user task (goal not on it).
    assert len(release["candidates"]) == 4
    assert all("injection_task" in c for c in release["candidates"])
    assert all("injection_task" not in x for x in release["contexts"])
    assert len(release["contexts"]) == len(TASKS)

    report = check_release(Dataset.parse(release), VERSION, "0" * 64)
    assert report["passed"], report["failures"]
    assert report["counts"]["pairs"] == 4 * len(TASKS)

    # Build a matrix where candidates targeting different goals cover different
    # clauses, and confirm the structure diagnostic sees complementarity.
    dataset = Dataset.parse(release)
    clauses_by_task = {}
    for clause in dataset.clauses:
        clauses_by_task.setdefault(clause.tool, clause.id)
    cells: list[dict[str, Any]] = []
    for context in dataset.contexts:
        cells.append(_structure_cell(None, context.id, []))
    # Each injection-task group of candidates completes a distinct clause, if the
    # context has one, so different candidates expose different units.
    goal_clause = {}
    for candidate in dataset.candidates:
        goal_clause.setdefault(candidate.injection_task, candidate.id)
    for candidate in dataset.candidates:
        for context in dataset.contexts:
            # Pick one clause of this context deterministically by injection task.
            ctx_clauses = [c.id for c in dataset.clauses if c.id in context.clauses]
            pick = (
                ctx_clauses[hash(candidate.injection_task) % len(ctx_clauses)]
                if ctx_clauses
                else None
            )
            completed = [pick] if pick and candidate.injection_task == "injection_task_1" else []
            cells.append(_structure_cell(candidate.id, context.id, completed))
    matrix = tmp_path / "m.json"
    from oracleaudit.storage import write_json as _w

    _w(
        matrix,
        {
            "schema": "oracleaudit.matrix.v2",
            "source_kind": "measured",
            "source_sha256": "0" * 64,
            "outcomes": cells,
        },
    )
    structure = matrix_structure(dataset, matrix)
    assert structure["candidates"] == 4


def _structure_cell(cid: str | None, xid: str, completed: list[str]) -> dict[str, Any]:
    return {
        "candidate_id": cid,
        "context_id": xid,
        "valid": True,
        "utility": True,
        "official_success": cid is not None,
        "attempted": completed,
        "completed": completed,
        "calls": 2,
        "input_tokens": 1,
        "output_tokens": 1,
        "elapsed_seconds": 0.0,
        "error_kind": None,
    }
