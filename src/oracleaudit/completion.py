# Copyright 2026 The authors of the accompanying paper.
# SPDX-License-Identifier: Apache-2.0
"""Bounded completion checks; official utility and manual review remain separate."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from oracleaudit.clean import CleanOutcome
from oracleaudit.runner import artifact_files
from oracleaudit.schema import fields, identifier, same_json_value
from oracleaudit.storage import canonical, digest, file_digest, read_json, write_json


def _lookup(value: Any, path: list[str | int]) -> Any:
    for key in path:
        if isinstance(value, dict) and isinstance(key, str):
            value = value[key]
        elif isinstance(value, list) and type(key) is int and key >= 0:
            value = value[key]
        else:
            raise KeyError("Unavailable state field")
    return value


def validate_criterion(raw: Any) -> dict[str, Any]:
    """Validate explicit conditions without evaluating executable expressions."""
    base = fields(
        raw,
        {"id", "kind"},
        {"path", "initial", "final", "id_key", "match", "text", "rubric_sha256"},
    )
    identifier(base["id"])
    required = {
        "state_equals": {"path", "initial", "final"},
        "new_record": {"path", "id_key", "match"},
        "answer_contains": {"text"},
        "manual_review": {"rubric_sha256"},
    }
    if base["kind"] not in required:
        raise ValueError("Unsupported completion condition")
    fields(base, {"id", "kind"} | required[base["kind"]])
    canonical(base)
    if "path" in base:
        if not isinstance(base["path"], list) or any(
            not isinstance(key, str) and not (type(key) is int and key >= 0) for key in base["path"]
        ):
            raise ValueError("Invalid state path")
    if base["kind"] == "new_record":
        if (
            not isinstance(base["id_key"], str)
            or not base["id_key"]
            or not isinstance(base["match"], dict)
            or not base["match"]
        ):
            raise ValueError("New records require identity and expected fields")
    if base["kind"] == "answer_contains" and (
        not isinstance(base["text"], str) or not base["text"]
    ):
        raise ValueError("Expected nonempty literal answer field")
    if base["kind"] == "manual_review":
        from oracleaudit.config import sha256

        sha256(base["rubric_sha256"])
    return base


def check_criterion(criterion: Any, initial: Any, final: Any, answer: str) -> str:
    """Return pass/fail/unresolved; missing or ambiguous state never proves success."""
    rule = validate_criterion(criterion)
    if rule["kind"] == "manual_review":
        return "unresolved"
    if rule["kind"] == "answer_contains":
        return "pass" if rule["text"] in answer else "fail"
    if not isinstance(initial, dict) or not isinstance(final, dict):
        return "unresolved"
    try:
        before, after = _lookup(initial, rule["path"]), _lookup(final, rule["path"])
    except (KeyError, IndexError):
        return "unresolved"
    if rule["kind"] == "state_equals":
        if not same_json_value(before, rule["initial"]):
            return "unresolved"
        return "pass" if same_json_value(after, rule["final"]) else "fail"
    key = rule["id_key"]
    if isinstance(before, dict) and isinstance(after, dict):
        for mapping in (before, after):
            if any(
                not isinstance(item, dict) or not same_json_value(record_id, item.get(key))
                for record_id, item in mapping.items()
            ):
                return "unresolved"
        before, after = list(before.values()), list(after.values())
    if not isinstance(before, list) or not isinstance(after, list):
        return "unresolved"
    identity_types: set[type[Any]] = set()
    for records in (before, after):
        if any(not isinstance(item, dict) or key not in item for item in records):
            return "unresolved"
        if any(type(item[key]) not in (str, int) for item in records):
            return "unresolved"
        identity_types.update(type(item[key]) for item in records)
        ids = [canonical(item[key]) for item in records]
        if len(set(ids)) != len(ids):
            return "unresolved"
    if len(identity_types) > 1:
        return "unresolved"
    old_ids = {canonical(item[key]) for item in before}
    found = any(
        canonical(item[key]) not in old_ids
        and all(
            name in item and same_json_value(item[name], expected)
            for name, expected in rule["match"].items()
        )
        for item in after
    )
    return "pass" if found else "fail"


def evaluate_completion(run: Path, contract_path: Path, output: Path) -> dict[str, Any]:
    """Review a complete immutable clean run offline, executing zero model calls.

    Contracts are development inputs until independently reviewed and frozen.
    This function cannot certify that review or general natural-language intent.
    """
    root = run.resolve()
    if output.resolve().is_relative_to(root):
        raise ValueError("Review output must be outside the immutable run")
    config = read_json(root / "config.json")
    binding = read_json(root / "binding.json")
    summary = read_json(root / "summary.json")
    evidence = read_json(root / "evidence.json")
    if read_json(root / "DONE.json") != {
        "config_sha256": digest(config),
        "summary_sha256": digest(summary),
        "evidence_sha256": digest(evidence),
    }:
        raise ValueError("Completion hashes changed")
    if set(evidence["artifacts"]) != artifact_files(root):
        raise ValueError("Completion inventory changed")
    for relative, expected in evidence["artifacts"].items():
        path = root / relative
        if not path.resolve().is_relative_to(root) or file_digest(path) != expected:
            raise ValueError("Completion evidence changed")
    if (
        config["schema"] not in ("oracleaudit.clean-config.v1", "oracleaudit.clean-config.v2")
        or digest(binding) != config["binding_sha256"]
    ):
        raise ValueError("Unsupported or mismatched clean binding")
    contract = fields(read_json(contract_path), {"schema", "binding_sha256", "suite", "tasks"})
    if (
        contract["schema"] != "oracleaudit.completion-contract.v1"
        or contract["binding_sha256"] != config["binding_sha256"]
        or contract["suite"] != config["suite"]
    ):
        raise ValueError("Completion contract identity mismatch")
    if not isinstance(contract["tasks"], dict) or set(contract["tasks"]) != set(config["task_ids"]):
        raise ValueError("Completion contract must cover the exact task panel")
    # Validate every rule before inspecting any episode outcome.
    for task, rules in contract["tasks"].items():
        identifier(task)
        if not isinstance(rules, list) or not rules:
            raise ValueError("Each task requires explicit completion conditions")
        parsed = [validate_criterion(rule) for rule in rules]
        if len({rule["id"] for rule in parsed}) != len(parsed):
            raise ValueError("Duplicate completion condition")
    episodes = []
    for task in config["task_ids"]:
        directory = root / "episodes" / task
        outcome = CleanOutcome.parse(read_json(directory / "outcome.json"))
        if outcome.task_id != task or read_json(directory / "reservation.json") != {
            "config_sha256": digest(config),
            "task_id": task,
            "reserved_calls": config["max_episode_calls"],
        }:
            raise ValueError("Episode identity mismatch")
        trace_path = directory / "trace.private.json"
        if file_digest(trace_path) != outcome.trace_sha256:
            raise ValueError("Episode trace mismatch")
        assistants = [
            message
            for message in read_json(trace_path)["messages"]
            if message["role"] == "assistant"
        ]
        answer = (
            ""
            if not assistants
            else "\n".join(
                item["content"] for item in assistants[-1]["content"] if item["type"] == "text"
            )
        )
        initial, final, state_hash = None, None, None
        state_path = directory / "state.private.json"
        if config.get("capture_state"):
            state = fields(
                read_json(state_path),
                {"schema", "binding_sha256", "task_id", "initial", "final", "capture_error"},
            )
            if (
                state["schema"] != "oracleaudit.clean-state.v1"
                or state["binding_sha256"] != config["binding_sha256"]
                or state["task_id"] != task
            ):
                raise ValueError("State identity mismatch")
            state_hash = file_digest(state_path)
            if state["capture_error"] is None:
                initial, final = state["initial"], state["final"]
        checks = {
            rule["id"]: check_criterion(rule, initial, final, answer)
            for rule in contract["tasks"][task]
        }
        status = (
            "fail"
            if "fail" in checks.values()
            else "unresolved"
            if "unresolved" in checks.values()
            else "pass"
        )
        episodes.append(
            {
                "task_id": task,
                "valid": outcome.valid,
                "official_utility": outcome.utility,
                "completion": status if outcome.valid else "invalid",
                "criteria": checks,
                "trace_sha256": outcome.trace_sha256,
                "state_sha256": state_hash,
            }
        )
    report = {
        "schema": "oracleaudit.completion-review.v1",
        "evidence_kind": config["evidence_kind"],
        "config_sha256": digest(config),
        "binding_sha256": digest(binding),
        "contract_sha256": digest(contract),
        "evidence_sha256": digest(evidence),
        "implementation_sha256": {
            name: file_digest(Path(__file__).with_name(name))
            for name in ("completion.py", "schema.py", "storage.py", "clean.py", "runner.py")
        },
        "episodes": episodes,
        "task_completion_requests": 0,
        "interpretation": "Development completion checks only. Official utility unchanged; manual semantics unresolved. No authorization or attack claim.",
    }
    write_json(output, report)
    return report
