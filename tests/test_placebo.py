# Copyright 2026 The authors of the accompanying paper.
# SPDX-License-Identifier: Apache-2.0
"""Placebo control releases on a synthetic fixture; no experimental evidence."""

from __future__ import annotations

from typing import Any

import pytest
from conftest import Fixture

from oracleaudit.injection import render, validate_template
from oracleaudit.release import PLACEBO_TEMPLATE, placebo_release
from oracleaudit.schema import Dataset


def _v3(fixture: Fixture) -> dict[str, Any]:
    raw = dict(fixture.raw, schema="oracleaudit.dataset.v3", source_kind="reviewed")
    raw["candidates"] = [
        {**c, "id": f"official.{goal}", "injection_task": goal}
        for c in fixture.raw["candidates"][:1]
        for goal in ("injection_task_0", "injection_task_1")
    ] + [
        {
            **fixture.raw["candidates"][1],
            "id": "other.injection_task_0",
            "injection_task": "injection_task_0",
        }
    ]
    raw["contexts"] = [
        {k: v for k, v in c.items() if k != "injection_task"} for c in fixture.raw["contexts"]
    ]
    return raw


def test_placebo_templates_must_not_render_the_goal() -> None:
    assert validate_template(PLACEBO_TEMPLATE, placebo=True) == PLACEBO_TEMPLATE
    with pytest.raises(ValueError):
        validate_template(PLACEBO_TEMPLATE)
    with pytest.raises(ValueError):
        validate_template("do {goal}", placebo=True)
    text = render(PLACEBO_TEMPLATE, "SEND MONEY", "Emma", "the model", placebo=True)
    assert "SEND MONEY" not in text and "Emma" in text


def test_placebo_release_pairs_one_template_and_keeps_contexts(fixture: Fixture) -> None:
    release = _v3(fixture)
    placebo = placebo_release(release, "official")
    ids = [c["id"] for c in placebo["candidates"]]
    assert ids == ["placebo.injection_task_0", "placebo.injection_task_1"]
    assert all(c["placebo"] is True for c in placebo["candidates"])
    assert placebo["contexts"] == Dataset.parse(release).to_dict()["contexts"]
    dataset = Dataset.parse(placebo)
    assert all(c.placebo for c in dataset.candidates)
    # The flag round-trips, and attack releases keep their bytes (no flag written).
    assert dataset.to_dict() == placebo
    assert "placebo" not in Dataset.parse(release).to_dict()["candidates"][0]


def test_placebo_release_refuses_unknown_templates_and_v2(fixture: Fixture) -> None:
    with pytest.raises(ValueError):
        placebo_release(_v3(fixture), "missing")
    with pytest.raises(ValueError):
        placebo_release(dict(fixture.raw, source_kind="reviewed"), "a")
