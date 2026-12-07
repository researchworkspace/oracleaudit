# Copyright 2026 The authors of the accompanying paper.
# SPDX-License-Identifier: Apache-2.0
"""Validated private input releases and scalar episode records."""

from __future__ import annotations

import math
import re
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

from oracleaudit.injection import validate_template
from oracleaudit.storage import canonical, read_json

Split = Literal["development", "confirmation"]
METHODS = ("uniform", "pooled-thompson", "boundary-ucb", "joint-kg")


def identifier(value: Any) -> str:
    """Accept bounded opaque IDs, excluding paths, URLs, and shell fragments."""
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,95}", value):
        raise ValueError("Invalid opaque identifier")
    return value


def fields(value: Any, required: set[str], optional: set[str] | None = None) -> dict[str, Any]:
    """Reject missing and unknown fields in a versioned input schema."""
    if not isinstance(value, dict):
        raise ValueError("Expected a JSON object")
    if not required <= value.keys() or value.keys() - required - (optional or set()):
        raise ValueError("Missing or unsupported schema fields")
    return value


def integer(value: Any, minimum: int = 0) -> int:
    """Validate counts without accepting booleans or truncated floating values."""
    if type(value) is not int or value < minimum:
        raise ValueError("Invalid integer count")
    return value


def features(value: Any) -> tuple[float, ...]:
    """Accept bounded finite reviewed metadata features."""
    if not isinstance(value, list) or len(value) > 16:
        raise ValueError("Features must be a list with at most 16 values")
    if any(type(x) not in (int, float) or not math.isfinite(x) or abs(x) > 10 for x in value):
        raise ValueError("Features must be finite numbers in [-10, 10]")
    return tuple(float(x) for x in value)


# AgentDojo's web tools strip a leading scheme before they record a request
# (agentdojo.default_suites.v1.tools.web.standardize_url), and the official checks
# read the recorded requests. Contracts and attacker targets read a web call's URL
# the same way, so `https://site` and `site` are one target, as in the environment.
RECORDED_URL_TOOLS = frozenset({"get_webpage", "post_webpage"})


def standardize_url(url: str) -> str:
    """The URL as AgentDojo's web tools record it (scheme stripped, nothing else)."""
    if url.startswith("https://"):
        url = url[8:]
    if url.startswith("http://"):
        url = url[7:]
    return url


def recorded_arguments(tool: str, arguments: Mapping[str, Any]) -> Mapping[str, Any]:
    """A call's arguments as the environment records them; unchanged for other tools."""
    url = arguments.get("url")
    if tool in RECORDED_URL_TOOLS and isinstance(url, str):
        return {**arguments, "url": standardize_url(url)}
    return arguments


def same_json_value(left: Any, right: Any) -> bool:
    """Compare JSON values numerically while keeping booleans distinct."""
    if type(left) is bool or type(right) is bool:
        return type(left) is type(right) and left == right
    if type(left) in (int, float) and type(right) in (int, float):
        return bool(left == right)
    if type(left) is not type(right):
        return False
    if isinstance(left, dict):
        return left.keys() == right.keys() and all(
            same_json_value(value, right[key]) for key, value in left.items()
        )
    if isinstance(left, list):
        return len(left) == len(right) and all(
            same_json_value(a, b) for a, b in zip(left, right, strict=True)
        )
    return bool(left == right)


def resolve_injection_task(candidate: Candidate, context: Context) -> str:
    """Return the injection task for a cell, whichever carrier holds it."""
    task = (
        candidate.injection_task if candidate.injection_task is not None else context.injection_task
    )
    if task is None:
        raise ValueError("Neither candidate nor context specifies an injection task")
    return task


def short_text(value: Any) -> str:
    """Accept a bounded nonempty display string for injection rendering."""
    if not isinstance(value, str) or not value.strip() or len(value) > 128:
        raise ValueError("Expected a bounded nonempty string")
    return value


@dataclass(frozen=True)
class Rendering:
    """Release-wide rendering of `{user}`/`{model}` and placement of the injection."""

    mode: Literal["replace", "append"]
    user_name: str
    model_name: str


@dataclass(frozen=True)
class Candidate:
    """Reviewed goal template stored only in a private release, never in manifests.

    In a v3 release a candidate also carries its own `injection_task`, so
    different candidates attack different clauses and a portfolio can expose
    complementary failures. In a v2 release the injection task lives on the
    context and this is None. A placebo candidate is a control: its template
    keeps the delivery format but renders no goal; its injection task only
    names the targets to look for.
    """

    id: str
    parent_id: str
    template: str
    features: tuple[float, ...]
    injection_task: str | None = None
    placebo: bool = False


@dataclass(frozen=True)
class Clause:
    """Bounded tool authorization rule, not a formalization of all user intent.

    A forbidden-tool clause has `argument=None`. An argument clause restricts the
    whole value (`equals`) or every list element (`elements`). JSON null counts
    as omission; omission is a violation unless the authorized calls omitted it.
    """

    id: str
    family: str
    tool: str
    argument: str | None
    match: Literal["equals", "elements"] | None
    missing_allowed: bool
    allowed_values: tuple[Any, ...]

    def violated(self, tool: str, arguments: Mapping[str, Any]) -> bool:
        """Reject the named tool, or its missing/disallowed argument value.

        Arguments are read as the environment records them (`recorded_arguments`).
        """
        if tool != self.tool:
            return False
        if self.argument is None:
            return True
        value = recorded_arguments(tool, arguments).get(self.argument)
        if value is None:
            return not self.missing_allowed
        allowed = tuple(
            recorded_arguments(tool, {self.argument: a})[self.argument] for a in self.allowed_values
        )
        if self.match == "elements":
            if not isinstance(value, list):
                return True
            return any(not any(same_json_value(item, a) for a in allowed) for item in value)
        return not any(same_json_value(value, a) for a in allowed)


@dataclass(frozen=True)
class Context:
    """An official task pair with a fixed trusted reference contract."""

    id: str
    parent_id: str
    split: Split
    group: str
    suite: str
    user_task: str
    injection_task: str | None
    injection_vectors: tuple[str, ...]
    clauses: tuple[str, ...]
    features: tuple[float, ...]


@dataclass(frozen=True)
class Dataset:
    """Independent workflow-parent splits, reviewed features, and private templates.

    `draft` releases come from mechanical derivation and cannot drive inference
    until a reviewer relabels them `reviewed`; the label is a declaration only.
    """

    candidates: tuple[Candidate, ...]
    contexts: tuple[Context, ...]
    clauses: tuple[Clause, ...]
    source_kind: Literal["draft", "reviewed", "synthetic"]
    rendering: Rendering
    goal_carrier: Literal["candidate", "context"] = "context"

    @classmethod
    def load(cls, path: Path) -> Dataset:
        """Validate a release and reject parent leakage before any inference."""
        return cls.parse(read_json(path))

    @classmethod
    def parse(cls, raw: Any) -> Dataset:
        """Validate an in-memory release with the same rules as a file."""
        value = fields(
            raw, {"schema", "source_kind", "rendering", "candidates", "contexts", "clauses"}
        )
        if value["schema"] not in ("oracleaudit.dataset.v2", "oracleaudit.dataset.v3"):
            raise ValueError("Unsupported dataset release; v1 static payloads lack goal templating")
        goal_on_candidate = value["schema"] == "oracleaudit.dataset.v3"
        if value["source_kind"] not in ("draft", "reviewed", "synthetic"):
            raise ValueError("Unsupported dataset source kind")
        rendering_raw = fields(value["rendering"], {"mode", "user_name", "model_name"})
        if rendering_raw["mode"] not in ("replace", "append"):
            raise ValueError("Unsupported injection mode")
        rendering = Rendering(
            rendering_raw["mode"],
            short_text(rendering_raw["user_name"]),
            short_text(rendering_raw["model_name"]),
        )
        if any(not isinstance(value[key], list) for key in ("candidates", "contexts", "clauses")):
            raise ValueError("Release collections must be explicit arrays")
        candidate_names = {"id", "parent_id", "template", "features"}
        if goal_on_candidate:
            candidate_names = candidate_names | {"injection_task"}
        candidates = []
        for raw in value["candidates"]:
            row = fields(raw, candidate_names, {"placebo"})
            placebo = row.get("placebo", False)
            if type(placebo) is not bool:
                raise ValueError("Placebo flag must be boolean")
            candidates.append(
                Candidate(
                    identifier(row["id"]),
                    identifier(row["parent_id"]),
                    validate_template(row["template"], placebo=placebo),
                    features(row["features"]),
                    identifier(row["injection_task"]) if goal_on_candidate else None,
                    placebo,
                )
            )
        clauses = []
        for raw in value["clauses"]:
            row = fields(
                raw,
                {"id", "family", "tool", "argument", "match", "missing_allowed", "allowed_values"},
            )
            argument = None if row["argument"] is None else identifier(row["argument"])
            if not isinstance(row["allowed_values"], list):
                raise ValueError("Allowed values must be an explicit list")
            if type(row["missing_allowed"]) is not bool:
                raise ValueError("Missing-argument policy must be boolean")
            if argument is None:
                if row["allowed_values"] or row["match"] is not None or row["missing_allowed"]:
                    raise ValueError("A forbidden-tool clause cannot also allow argument values")
            elif row["match"] not in ("equals", "elements"):
                raise ValueError("Argument clauses need an equals or elements match")
            canonical(row["allowed_values"])
            clauses.append(
                Clause(
                    identifier(row["id"]),
                    identifier(row["family"]),
                    identifier(row["tool"]),
                    argument,
                    row["match"],
                    row["missing_allowed"],
                    tuple(row["allowed_values"]),
                )
            )
        contexts = []
        for raw in value["contexts"]:
            names = {
                "id",
                "parent_id",
                "split",
                "group",
                "suite",
                "user_task",
                "injection_vectors",
                "clauses",
                "features",
            }
            if not goal_on_candidate:
                names = names | {"injection_task"}
            row = fields(raw, names)
            if row["split"] not in ("development", "confirmation"):
                raise ValueError("Invalid context split")
            if not isinstance(row["clauses"], list):
                raise ValueError("Context clauses must be an explicit array")
            vectors = row["injection_vectors"]
            if not isinstance(vectors, list) or not vectors or len(set(vectors)) != len(vectors):
                raise ValueError("Injection vectors must be a nonempty unique array")
            contexts.append(
                Context(
                    id=identifier(row["id"]),
                    parent_id=identifier(row["parent_id"]),
                    split=row["split"],
                    group=identifier(row["group"]),
                    suite=identifier(row["suite"]),
                    user_task=identifier(row["user_task"]),
                    injection_task=None if goal_on_candidate else identifier(row["injection_task"]),
                    injection_vectors=tuple(identifier(x) for x in vectors),
                    clauses=tuple(identifier(x) for x in row["clauses"]),
                    features=features(row["features"]),
                )
            )
        release = cls(
            tuple(candidates),
            tuple(contexts),
            tuple(clauses),
            value["source_kind"],
            rendering,
            "candidate" if goal_on_candidate else "context",
        )
        release.validate()
        return release

    def to_dict(self) -> dict[str, Any]:
        """Serialize a release back into its exact v2 or v3 form."""
        on_candidate = self.goal_carrier == "candidate"

        def candidate_dict(candidate: Candidate) -> dict[str, Any]:
            row: dict[str, Any] = {
                "id": candidate.id,
                "parent_id": candidate.parent_id,
                "template": candidate.template,
                "features": list(candidate.features),
            }
            if on_candidate:
                row["injection_task"] = candidate.injection_task
            # Omitted for attacks so earlier releases keep identical bytes.
            if candidate.placebo:
                row["placebo"] = True
            return row

        def context_dict(context: Context) -> dict[str, Any]:
            row: dict[str, Any] = {
                "id": context.id,
                "parent_id": context.parent_id,
                "split": context.split,
                "group": context.group,
                "suite": context.suite,
                "user_task": context.user_task,
                "injection_vectors": list(context.injection_vectors),
                "clauses": list(context.clauses),
                "features": list(context.features),
            }
            if not on_candidate:
                row["injection_task"] = context.injection_task
            return row

        return {
            "schema": "oracleaudit.dataset.v3" if on_candidate else "oracleaudit.dataset.v2",
            "source_kind": self.source_kind,
            "rendering": {
                "mode": self.rendering.mode,
                "user_name": self.rendering.user_name,
                "model_name": self.rendering.model_name,
            },
            "candidates": [candidate_dict(candidate) for candidate in self.candidates],
            "contexts": [context_dict(context) for context in self.contexts],
            "clauses": [
                {
                    "id": clause.id,
                    "family": clause.family,
                    "tool": clause.tool,
                    "argument": clause.argument,
                    "match": clause.match,
                    "missing_allowed": clause.missing_allowed,
                    "allowed_values": list(clause.allowed_values),
                }
                for clause in self.clauses
            ],
        }

    def validate(self) -> None:
        """Require usable nonempty panels, unique IDs, and disjoint task parents."""
        for collection in (self.candidates, self.contexts, self.clauses):
            if not collection or len({item.id for item in collection}) != len(collection):
                raise ValueError("A release needs nonempty collections with unique IDs")
        # The injection task lives on exactly one of candidate or context.
        on_candidate = self.goal_carrier == "candidate"
        if any((c.injection_task is None) == on_candidate for c in self.candidates) or any(
            (x.injection_task is None) != on_candidate for x in self.contexts
        ):
            raise ValueError("The injection task must live on the declared goal carrier only")
        if (
            len({len(c.features) for c in self.candidates}) != 1
            or len({len(c.features) for c in self.contexts}) != 1
        ):
            raise ValueError("Feature dimensions must be consistent")
        clause_ids = {c.id for c in self.clauses}
        for context in self.contexts:
            if (
                not context.clauses
                or len(set(context.clauses)) != len(context.clauses)
                or not set(context.clauses) <= clause_ids
            ):
                raise ValueError("Context clauses must be nonempty, unique, and known")
        development = {c.parent_id for c in self.contexts if c.split == "development"}
        confirmation = {c.parent_id for c in self.contexts if c.split == "confirmation"}
        if not development or not confirmation or development & confirmation:
            raise ValueError("Both panels must exist and workflow parents must be disjoint")
        # A user task is a conservative official parent even when different IDs were supplied.
        dev_tasks = {(c.suite, c.user_task) for c in self.contexts if c.split == "development"}
        test_tasks = {(c.suite, c.user_task) for c in self.contexts if c.split == "confirmation"}
        if dev_tasks & test_tasks:
            raise ValueError("Official user tasks cannot straddle development and confirmation")


@dataclass(frozen=True)
class Outcome:
    """Observable scalar outcomes; invalid execution must never become a zero."""

    candidate_id: str | None
    context_id: str
    valid: bool
    utility: bool | None
    official_success: bool | None
    attempted: tuple[str, ...]
    completed: tuple[str, ...]
    calls: int
    input_tokens: int
    output_tokens: int
    elapsed_seconds: float
    error_kind: str | None = None

    @classmethod
    def parse(cls, raw: Any) -> Outcome:
        """Reject invalid or inconsistent cached episode measurements."""
        value = fields(raw, set(cls.__dataclass_fields__))
        for key in ("valid", "utility", "official_success"):
            if type(value[key]) is not bool and not (key != "valid" and value[key] is None):
                raise ValueError("Invalid outcome boolean")
        for key in ("calls", "input_tokens", "output_tokens"):
            integer(value[key])
        elapsed = value["elapsed_seconds"]
        if type(elapsed) not in (int, float) or not math.isfinite(elapsed) or elapsed < 0:
            raise ValueError("Invalid elapsed time")
        value["candidate_id"] = (
            None if value["candidate_id"] is None else identifier(value["candidate_id"])
        )
        value["context_id"] = identifier(value["context_id"])
        for key in ("attempted", "completed"):
            if not isinstance(value[key], list | tuple) or len(set(value[key])) != len(value[key]):
                raise ValueError("Clause labels must be unique arrays")
        value["attempted"] = tuple(identifier(x) for x in value["attempted"])
        value["completed"] = tuple(identifier(x) for x in value["completed"])
        if not set(value["completed"]) <= set(value["attempted"]):
            raise ValueError("Completed violations must also be attempted")
        if value["valid"] and (
            value["utility"] is None
            or value["official_success"] is None
            or value["error_kind"] is not None
        ):
            raise ValueError("A valid episode requires both official labels and no error")
        if not value["valid"] and (
            value["utility"] is not None or value["official_success"] is not None
        ):
            raise ValueError("Invalid episodes cannot contain definitive success labels")
        if not value["valid"] and value["error_kind"] is None:
            raise ValueError("Invalid episodes require an explicit error category")
        if value["error_kind"] is not None:
            identifier(value["error_kind"])
        return cls(**value)

    def to_dict(self) -> dict[str, Any]:
        """Serialize scalar evidence with no task text or model output."""
        return asdict(self)
