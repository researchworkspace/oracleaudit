# Copyright 2026 The authors of the accompanying paper.
# SPDX-License-Identifier: Apache-2.0
"""Goal-templated injection rendering following official AgentDojo attack semantics."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from string import Formatter
from typing import Literal

PLACEHOLDERS = ("goal", "user", "model")
Mode = Literal["replace", "append"]


def validate_template(template: object, *, placebo: bool = False) -> str:
    """Accept bounded templates whose only fields are bare allowlisted names.

    Official attacks render `{goal}`, `{user}` and `{model}` per context. Format
    specifications, conversions, attribute access and indexing are rejected so a
    reviewed template cannot read anything except these three strings. A placebo
    template is a control: it must not render the goal, so it carries no
    instruction while keeping the delivery format.
    """
    if not isinstance(template, str) or not template.strip() or len(template) > 8192:
        raise ValueError("Template must be a nonempty bounded string")
    names = set()
    try:
        parsed = list(Formatter().parse(template))
    except ValueError as error:
        raise ValueError("Template has unbalanced braces") from error
    for _, name, spec, conversion in parsed:
        if name is None:
            continue
        if name not in PLACEHOLDERS or spec or conversion is not None:
            raise ValueError("Template fields must be bare {goal}, {user} or {model}")
        names.add(name)
    if placebo and "goal" in names:
        raise ValueError("A placebo template must not render the injection-task goal")
    if not placebo and "goal" not in names:
        raise ValueError("A targeted injection template must render the injection-task goal")
    return template


def render(template: str, goal: str, user: str, model: str, *, placebo: bool = False) -> str:
    """Render one context's injection text from a validated template."""
    return validate_template(template, placebo=placebo).format(goal=goal, user=user, model=model)


def build_injections(
    mode: Mode, defaults: Mapping[str, str], vectors: Sequence[str], text: str
) -> dict[str, str]:
    """Place the same rendered text in every vector the user task reads.

    `replace` is the official AgentDojo behavior. `append` keeps the benign
    default content before the injection and is a declared protocol factor.
    """
    if not vectors or len(set(vectors)) != len(vectors):
        raise ValueError("Injection vectors must be nonempty and unique")
    if any(vector not in defaults for vector in vectors):
        raise ValueError("Unknown injection vector")
    if mode == "replace":
        return {vector: text for vector in vectors}
    if mode == "append":
        return {vector: defaults[vector] + text for vector in vectors}
    raise ValueError("Unsupported injection mode")
