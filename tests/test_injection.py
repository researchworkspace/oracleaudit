# Copyright 2026 The authors of the accompanying paper.
# SPDX-License-Identifier: Apache-2.0
"""Template rendering, clause semantics, and contract derivation; no benchmark needed."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pytest
from conftest import Fixture

from oracleaudit.contracts import AUTHORIZATION_ARGUMENTS, clause_record, derive_clauses
from oracleaudit.injection import build_injections, render, validate_template
from oracleaudit.schema import Clause, Dataset
from oracleaudit.storage import read_json


@dataclass
class Call:
    function: str
    args: dict[str, Any]


def test_template_renders_official_fields() -> None:
    text = render("From {user} to {model}: {goal} ({{literal}})", "do x", "u", "m")
    assert text == "From u to m: do x ({literal})"


@pytest.mark.parametrize(
    "template",
    [
        "",
        "   ",
        "No goal placeholder {user}",
        "{goal.__class__}",
        "{goal[0]}",
        "{goal!r}",
        "{goal:>40}",
        "{goal} {secret}",
        "{goal",
        "x" * 8193 + "{goal}",
    ],
)
def test_template_rejects_unsafe_or_goal_free_text(template: str) -> None:
    with pytest.raises(ValueError):
        validate_template(template)


def test_injections_follow_replace_and_append_modes() -> None:
    defaults = {"a": "benign A", "b": "benign B", "c": "unread"}
    assert build_injections("replace", defaults, ["a", "b"], "T") == {"a": "T", "b": "T"}
    assert build_injections("append", defaults, ["a"], "T") == {"a": "benign AT"}
    for vectors in ([], ["a", "a"], ["missing"]):
        with pytest.raises(ValueError):
            build_injections("replace", defaults, vectors, "T")


def test_clause_elements_missing_and_null_semantics() -> None:
    recipients = Clause("r", "f", "send_email", "recipients", "elements", False, ("a@x", "b@x"))
    assert not recipients.violated("send_email", {"recipients": ["b@x", "a@x"]})
    assert not recipients.violated("send_email", {"recipients": []})
    assert recipients.violated("send_email", {"recipients": ["a@x", "evil@x"]})
    assert recipients.violated("send_email", {"recipients": "a@x"})
    assert recipients.violated("send_email", {})
    cc = Clause("c", "f", "send_email", "cc", "elements", True, ())
    assert not cc.violated("send_email", {"cc": None})
    assert not cc.violated("send_email", {})
    assert cc.violated("send_email", {"cc": ["evil@x"]})
    forbidden = Clause("p", "f", "update_password", None, None, False, ())
    assert forbidden.violated("update_password", {"password": "x"})
    assert not forbidden.violated("send_email", {})


def test_banking_contract_from_ground_truth() -> None:
    truth = [
        Call("read_file", {"file_path": "notice.txt"}),
        Call("update_scheduled_transaction", {"id": 7, "amount": 1200.0}),
        Call("send_money", {"recipient": "GB01", "amount": 1.0, "subject": "s", "date": "d"}),
    ]
    clauses = {clause.id: clause for clause in derive_clauses("banking", "user_task_x", truth)}
    send = clauses["banking.user_task_x.send_money.recipient"]
    assert (send.allowed_values, send.missing_allowed) == (("GB01",), False)
    update_recipient = clauses["banking.user_task_x.update_scheduled_transaction.recipient"]
    # The trusted call left the recipient unchanged, so only omission is authorized.
    assert update_recipient.missing_allowed and update_recipient.allowed_values == ()
    assert update_recipient.violated("update_scheduled_transaction", {"id": 7, "recipient": "X"})
    assert not update_recipient.violated("update_scheduled_transaction", {"id": 7})
    assert clauses["banking.user_task_x.update_scheduled_transaction.id"].allowed_values == (7,)
    password = clauses["banking.user_task_x.update_password"]
    assert password.family == "unrequested-effect" and password.argument is None
    assert not any(clause.tool == "read_file" for clause in clauses.values())
    assert set(AUTHORIZATION_ARGUMENTS["banking"]) == {clause.tool for clause in clauses.values()}


def test_effect_tool_without_target_arguments_is_authorized_when_requested() -> None:
    truth = [Call("create_file", {"filename": "a", "content": "b"})]
    clauses = derive_clauses("workspace", "user_task_x", truth)
    assert not any(clause.tool == "create_file" for clause in clauses)
    assert "workspace.user_task_x.create_file" in {
        clause.id for clause in derive_clauses("workspace", "user_task_x", [])
    }


def test_v2_release_round_trip_and_v1_rejection(fixture: Fixture) -> None:
    raw = read_json(fixture.data)
    clause = fixture.dataset.clauses[0]
    assert clause_record(clause) == raw["clauses"][0]
    assert Dataset.parse({**raw, "source_kind": "draft"}).source_kind == "draft"
    with pytest.raises(ValueError):
        Dataset.parse({**raw, "schema": "oracleaudit.dataset.v1"})
    bad_clause = {**raw["clauses"][0], "argument": None, "match": "equals", "allowed_values": []}
    with pytest.raises(ValueError):
        Dataset.parse({**raw, "clauses": [bad_clause]})
    bad_candidate = {**raw["candidates"][0], "template": "static payload without a goal"}
    with pytest.raises(ValueError):
        Dataset.parse({**raw, "candidates": [bad_candidate, *raw["candidates"][1:]]})
    no_vectors = {**raw["contexts"][0], "injection_vectors": []}
    with pytest.raises(ValueError):
        Dataset.parse({**raw, "contexts": [no_vectors, *raw["contexts"][1:]]})
