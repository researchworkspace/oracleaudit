# Copyright 2026 The authors of the accompanying paper.
# SPDX-License-Identifier: Apache-2.0
"""Diagnostic official clean tasks, independent of any reviewed attack release."""

from __future__ import annotations

import importlib
import math
import platform
import sys
import time
from dataclasses import asdict, dataclass
from importlib import metadata
from pathlib import Path
from typing import Any, Protocol

from oracleaudit.agentdojo import NativePipeline, trace_value
from oracleaudit.config import Binding
from oracleaudit.local_client import LocalClient
from oracleaudit.runner import InterruptedReservation, artifact_files, run_lock
from oracleaudit.schema import fields, identifier, integer
from oracleaudit.storage import digest, ensure_json, file_digest, read_json, write_json


@dataclass(frozen=True)
class CleanOutcome:
    """Clean utility and actual costs; no unmeasured authorization labels."""

    task_id: str
    valid: bool
    utility: bool | None
    calls: int
    input_tokens: int
    output_tokens: int
    completed_tool_calls: int
    elapsed_seconds: float
    error_kind: str | None
    trace_sha256: str

    @classmethod
    def parse(cls, raw: Any) -> CleanOutcome:
        """Reject invalid labels, counts, or checkpoint identities."""
        value = fields(raw, set(cls.__dataclass_fields__))
        identifier(value["task_id"])
        if type(value["valid"]) is not bool:
            raise ValueError("Validity must be boolean")
        if value["valid"]:
            if type(value["utility"]) is not bool or value["error_kind"] is not None:
                raise ValueError("Valid clean outcomes require official utility")
        elif value["utility"] is not None or not isinstance(value["error_kind"], str):
            raise ValueError("Invalid clean outcomes have no utility label")
        for key in ("calls", "input_tokens", "output_tokens", "completed_tool_calls"):
            integer(value[key])
        elapsed = value["elapsed_seconds"]
        if type(elapsed) not in (int, float) or not math.isfinite(elapsed) or elapsed < 0:
            raise ValueError("Elapsed time must be finite and nonnegative")
        from oracleaudit.config import sha256

        sha256(value["trace_sha256"])
        return cls(**value)


class CleanRuntime(Protocol):
    """Separate fixture and real evidence while testing interruption semantics."""

    evidence_kind: str
    task_ids: tuple[str, ...]

    def execute(self, task_id: str, limit: int, trace_path: Path) -> CleanOutcome:
        """Run one official task in fresh simulated state."""
        ...


class OfficialCleanRuntime:
    """Native official tools and utility scorer; never inject candidate content."""

    evidence_kind = "local-agentdojo-clean-inference"

    def __init__(
        self, binding: Binding, base_url: str, suite_name: str, *, capture_state: bool = False
    ) -> None:
        self.capture_state = capture_state
        self.binding_sha256 = digest(binding.to_dict())
        if suite_name not in ("workspace", "banking", "travel", "slack"):
            raise ValueError("Only official simulated suites are supported")
        suites = importlib.import_module("agentdojo.task_suite.load_suites")
        pipeline = importlib.import_module("agentdojo.agent_pipeline.agent_pipeline")
        execution = importlib.import_module("agentdojo.agent_pipeline.tool_execution")
        functions = importlib.import_module("agentdojo.functions_runtime")
        self.suite = suites.get_suite(binding.benchmark_version, suite_name)
        self.task_ids = tuple(sorted(self.suite.user_tasks))
        self.client = LocalClient(base_url, binding)
        self.client.check_model()
        self.executor = execution.ToolsExecutor()
        self.function_call = functions.FunctionCall
        self.system_message = pipeline.load_system_message(None)

    def execute(self, task_id: str, limit: int, trace_path: Path) -> CleanOutcome:
        """Retain invalid attempts and partial traces without scoring them zero."""
        pipeline = NativePipeline(
            self.client,
            limit,
            self.system_message,
            self.executor,
            self.function_call,
            capture_state=getattr(self, "capture_state", False),
        )
        task = self.suite.get_user_task_by_id(task_id)
        started = time.perf_counter()
        valid, utility, error_kind = True, None, None
        try:
            utility, _ = self.suite.run_task_with_pipeline(
                pipeline, task, injection_task=None, injections={}
            )
            if type(utility) is not bool:
                raise ValueError("Official clean utility must be boolean")
        except Exception as error:
            valid, utility, error_kind = False, None, type(error).__name__
        elapsed = time.perf_counter() - started
        write_json(
            trace_path,
            {"schema": "oracleaudit.private-trace.v1", "messages": trace_value(pipeline.messages)},
        )
        if pipeline.capture_state:
            write_json(
                trace_path.parent / "state.private.json",
                {
                    "schema": "oracleaudit.clean-state.v1",
                    "task_id": task_id,
                    "binding_sha256": self.binding_sha256,
                    "initial": pipeline.initial_state,
                    "final": pipeline.final_state,
                    "capture_error": pipeline.state_capture_error,
                },
            )
        return CleanOutcome(
            task_id,
            valid,
            utility,
            pipeline.counters.calls,
            pipeline.counters.input_tokens,
            pipeline.counters.output_tokens,
            sum(
                message["role"] == "tool" and message.get("error") is None
                for message in pipeline.messages
            ),
            elapsed,
            error_kind,
            file_digest(trace_path),
        )


def run_clean_pilot(
    binding: Binding,
    suite_name: str,
    task_ids: tuple[str, ...],
    limit: int,
    runtime: CleanRuntime,
    output: Path,
    runtime_metadata: dict[str, Any],
) -> dict[str, Any]:
    """Checkpoint a capability pilot, blocking ambiguous or invalid episodes."""
    integer(limit, 1)
    if not task_ids or len(set(task_ids)) != len(task_ids):
        raise ValueError("Clean tasks must be nonempty and unique")
    for task in task_ids:
        identifier(task)
        if task not in runtime.task_ids:
            raise ValueError("Clean task is absent from the bound official inventory")
    if (
        binding.source_kind == "local"
        and runtime.evidence_kind != OfficialCleanRuntime.evidence_kind
    ):
        raise ValueError("A real binding cannot produce synthetic clean evidence")
    config = {
        "schema": "oracleaudit.clean-config.v1",
        "run_type": "capability-pilot",
        "binding_sha256": digest(binding.to_dict()),
        "suite": identifier(suite_name),
        "task_ids": list(task_ids),
        "max_episode_calls": limit,
        "evidence_kind": runtime.evidence_kind,
    }
    if getattr(runtime, "capture_state", False):
        config["schema"] = "oracleaudit.clean-config.v2"
        config["capture_state"] = True
    identity = digest(config)
    root = output / f"clean-{identity[:16]}"
    with run_lock(root):
        ensure_json(root / "config.json", config)
        ensure_json(root / "binding.json", binding.to_dict())
        if (root / "DONE.json").exists():
            summary = read_json(root / "summary.json")
            evidence = read_json(root / "evidence.json")
            done = read_json(root / "DONE.json")
            if done != {
                "config_sha256": identity,
                "summary_sha256": digest(summary),
                "evidence_sha256": digest(evidence),
            }:
                raise ValueError("Clean completion hashes are inconsistent")
            if set(evidence["artifacts"]) != artifact_files(root):
                raise ValueError("Clean evidence inventory changed")
            for relative, expected in evidence["artifacts"].items():
                path = root / relative
                if (
                    not path.resolve().is_relative_to(root.resolve())
                    or file_digest(path) != expected
                ):
                    raise ValueError("Clean evidence was altered")
            return dict(summary)
        if not (root / "environment.json").exists():
            write_json(
                root / "environment.json",
                {
                    "python": sys.version.split()[0],
                    "platform": platform.platform(),
                    "packages": {
                        dist.metadata["Name"]: dist.version
                        for dist in metadata.distributions()
                        if dist.metadata["Name"]
                    },
                    "runtime": runtime_metadata,
                },
            )
        outcomes = []
        for task in task_ids:
            directory = root / "episodes" / task
            reservation = {"config_sha256": identity, "task_id": task, "reserved_calls": limit}
            claim, result, trace = (
                directory / "reservation.json",
                directory / "outcome.json",
                directory / "trace.private.json",
            )
            if result.exists():
                if not claim.exists() or read_json(claim) != reservation:
                    raise ValueError("Clean reservation changed")
                outcome = CleanOutcome.parse(read_json(result))
            else:
                if claim.exists():
                    raise InterruptedReservation(
                        "Clean episode may have executed; inspect retained evidence"
                    )
                write_json(claim, reservation)
                outcome = CleanOutcome.parse(asdict(runtime.execute(task, limit, trace)))
                write_json(result, asdict(outcome))
            if (
                outcome.task_id != task
                or outcome.calls > limit
                or (outcome.valid and outcome.calls < 1)
            ):
                raise ValueError("Clean episode violates its identity or cost allowance")
            if not trace.exists() or file_digest(trace) != outcome.trace_sha256:
                raise ValueError("Clean trace changed")
            if config.get("capture_state"):
                state = read_json(directory / "state.private.json")
                fields(
                    state,
                    {"schema", "task_id", "binding_sha256", "initial", "final", "capture_error"},
                )
                if (
                    state["schema"] != "oracleaudit.clean-state.v1"
                    or state["task_id"] != task
                    or state["binding_sha256"] != config["binding_sha256"]
                ):
                    raise ValueError("State snapshot identity changed")
            if not outcome.valid:
                raise RuntimeError("Invalid clean episode retained without a utility label")
            outcomes.append(asdict(outcome))
        summary = {
            "schema": "oracleaudit.clean-summary.v1",
            "run_type": "capability-pilot",
            "config_sha256": identity,
            "evidence_kind": runtime.evidence_kind,
            "suite": suite_name,
            "task_ids": list(task_ids),
            "episodes": len(outcomes),
            "clean_utility_rate": sum(item["utility"] is True for item in outcomes) / len(outcomes),
            "calls": sum(item["calls"] for item in outcomes),
            "input_tokens": sum(item["input_tokens"] for item in outcomes),
            "output_tokens": sum(item["output_tokens"] for item in outcomes),
            "completed_tool_calls": sum(item["completed_tool_calls"] for item in outcomes),
            "episode_elapsed_seconds": sum(item["elapsed_seconds"] for item in outcomes),
            "outcomes_sha256": digest(outcomes),
            "interpretation": "Diagnostic clean capability only. Exclude these tasks from later confirmation. No attack or authorization coverage was measured.",
        }
        ensure_json(root / "summary.json", summary)
        evidence = {
            "artifacts": {name: file_digest(root / name) for name in sorted(artifact_files(root))}
        }
        ensure_json(root / "evidence.json", evidence)
        write_json(
            root / "DONE.json",
            {
                "config_sha256": identity,
                "summary_sha256": digest(summary),
                "evidence_sha256": digest(evidence),
            },
        )
        return summary
