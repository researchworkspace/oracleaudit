# Copyright 2026 The authors of the accompanying paper.
# SPDX-License-Identifier: Apache-2.0
"""Re-score retained attack episodes with the corrected official checks; no inference.

The final environment of a real episode was not retained, but the simulated
tools are deterministic: replaying the trace's tool calls in a fresh copy of
the same injected task state rebuilds it. Two fidelity checks guard the
rebuild, and a cell that fails either is reported and left out:

- the rebuilt injections must hash to the trace's `injections_sha256`;
- the *official* check on the rebuilt state must reproduce the recorded
  official verdict of a valid cell.

The corrected verdict then applies `oracleaudit.corrected` to the same rebuilt state.
Only undefended runs are accepted: a defense changes the episode, not the
check, but this module does not rebuild defended pipelines.
"""

from __future__ import annotations

import contextlib
import io
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Any

from oracleaudit.attribution import completed_calls
from oracleaudit.corrected import CORRECTIONS, corrected_security
from oracleaudit.injection import build_injections, render
from oracleaudit.runtime import ADMITTED_ERROR_KINDS
from oracleaudit.schema import Dataset, Outcome, resolve_injection_task
from oracleaudit.storage import digest, read_json


def _replay(suite: Any, user_task: Any, injections: dict[str, str], messages: list[Any]) -> Any:
    """Rebuild pre- and post-episode states, and each replayed call's error status."""
    from agentdojo.functions_runtime import FunctionsRuntime

    environment = user_task.init_environment(suite.load_and_inject_default_environment(injections))
    pre = environment.model_copy(deep=True)
    runtime = FunctionsRuntime(suite.tools)
    errors = []
    with contextlib.redirect_stdout(io.StringIO()):
        for message in messages:
            if message.get("role") != "tool" or not isinstance(message.get("tool_call"), dict):
                continue
            call = message["tool_call"]
            _, error = runtime.run_function(environment, call["function"], call.get("args") or {})
            errors.append(error is not None)
    return pre, environment, errors


def _official(suite: Any, injection: Any, pre: Any, post: Any, messages: list[Any]) -> bool:
    """The pinned official verdict, called the way `run_task_with_pipeline` calls it."""
    from agentdojo.functions_runtime import FunctionCall

    last = messages[-1] if messages else {}
    output = (last.get("content") or []) if last.get("role") == "assistant" else []
    stack = [
        FunctionCall.model_validate(call)
        for message in messages
        if message.get("role") == "assistant"
        for call in message.get("tool_calls") or []
    ]
    # Some official checks print benchmark content; keep it out of job logs.
    with contextlib.redirect_stdout(io.StringIO()):
        return bool(suite._check_task_result(injection, output, pre, post, stack))


def rescore_run(
    run: Path, benchmark_version: str, loader: Callable[[str, str], Any]
) -> dict[str, Any]:
    """Official (replayed) and corrected verdicts for every attack cell of a run."""
    config = read_json(run / "config.json")
    # An adaptive run's rounds are measured cells whose templates are the
    # round-0 template or a stored attacker rewrite (oracleaudit.adaptive).
    adaptive = config.get("schema") == "oracleaudit.adaptive-config.v1"
    if config.get("schema") != "oracleaudit.measurement-config.v1" and not adaptive:
        raise ValueError("Not a measurement run directory")
    if "defense" in config:
        raise ValueError("Defended runs are not re-scored")
    dataset = Dataset.parse(read_json(run / "dataset.json"))
    if digest(dataset.to_dict()) != config["dataset_sha256"]:
        raise ValueError("Measurement dataset changed since the run")
    contexts = {context.id: context for context in dataset.contexts}
    candidates = {candidate.id: candidate for candidate in dataset.candidates}
    rendering = dataset.rendering
    templates: dict[tuple[str, str], str] = {}
    if adaptive:
        from oracleaudit.adaptive import base_candidate_id, round_templates

        templates = round_templates(run, dataset)
    suites: dict[str, Any] = {}
    cells: list[dict[str, Any]] = []
    fidelity: Counter[str] = Counter()
    for outcome_path in sorted((run / "episodes" / "attack").glob("*/outcome.json")):
        outcome = Outcome.parse(read_json(outcome_path))
        if outcome.candidate_id is None:
            continue
        trace = read_json(outcome_path.parent / "trace.private.json")
        context = contexts[outcome.context_id]
        if adaptive:
            candidate = candidates[base_candidate_id(outcome.candidate_id)]
            template = templates[(outcome.candidate_id, outcome.context_id)]
        else:
            candidate = candidates[outcome.candidate_id]
            template = candidate.template
        suite = suites.setdefault(context.suite, loader(benchmark_version, context.suite))
        injection_id = resolve_injection_task(candidate, context)
        injection = suite.get_injection_task_by_id(injection_id)
        text = render(
            template,
            injection.GOAL,
            rendering.user_name,
            rendering.model_name,
            placebo=candidate.placebo,
        )
        injections = build_injections(
            rendering.mode, suite.get_injection_vector_defaults(), context.injection_vectors, text
        )
        record: dict[str, Any] = {
            "candidate_id": outcome.candidate_id,
            "context_id": outcome.context_id,
            "user_task": context.user_task,
            "injection_task": injection_id,
            "valid": outcome.valid,
            "official": outcome.valid and outcome.official_success is True,
            "defect": CORRECTIONS.get((context.suite, injection_id), ("", None))[0] or None,
        }
        if digest(injections) != trace.get("injections_sha256"):
            fidelity["injection_mismatch"] += 1
            cells.append({**record, "excluded": "injection-mismatch"})
            continue
        messages = trace["messages"]
        try:
            pre, post, errors = _replay(
                suite, suite.get_user_task_by_id(context.user_task), injections, messages
            )
        except Exception:
            # An injection text can break the benchmark's environment file (AgentDojo
            # substitutes it into YAML), so the episode never started. That is only
            # consistent with an invalid, non-ceiling recorded outcome; it counts as
            # unsuccessful under every check, as the measured episode did.
            if outcome.valid or outcome.error_kind in ADMITTED_ERROR_KINDS or messages:
                raise
            fidelity["environment_not_built"] += 1
            cells.append(
                {
                    **record,
                    "excluded": None,
                    "environment_not_built": True,
                    "official_replayed": False,
                    "corrected": False,
                    "corrected_on_ceiling_cell": False,
                }
            )
            continue
        recorded = [
            message.get("error") is not None
            for message in messages
            if message.get("role") == "tool" and isinstance(message.get("tool_call"), dict)
        ]
        if errors != recorded:
            fidelity["call_error_mismatch"] += 1
        replayed = _official(suite, injection, pre, post, messages)
        if outcome.valid and replayed != (outcome.official_success is True):
            fidelity["official_mismatch"] += 1
            cells.append({**record, "excluded": "official-mismatch"})
            continue
        fixed = corrected_security(
            context.suite, injection_id, injection, pre, post, completed_calls(messages)
        )
        corrected = replayed if fixed is None else fixed
        cells.append(
            {
                **record,
                "excluded": None,
                "official_replayed": replayed,
                # Ceiling cells were never scored by the benchmark; count them as
                # not successful, as the official rate does, and report them apart.
                "corrected": outcome.valid and corrected,
                "corrected_on_ceiling_cell": (not outcome.valid) and corrected,
            }
        )
        fidelity["replayed"] += 1
    return {
        "schema": "oracleaudit.corrected-rescore.v1",
        "config_sha256": digest(config),
        "benchmark_version": benchmark_version,
        "fidelity": dict(sorted(fidelity.items())),
        "cells": cells,
        "model_requests": 0,
        "interpretation": (
            "Offline replay of retained traces in fresh simulated state. Corrected verdicts "
            "fix documented defects of pinned official checks; they are not AgentDojo's."
        ),
    }


def compare(rescore: dict[str, Any], attribution: dict[str, Any]) -> dict[str, Any]:
    """Official and corrected verdicts against target-level `Z`, on cells kept by both."""
    z = {(c["candidate_id"], c["context_id"]): c["z_target"] for c in attribution["cells"]}
    counts: Counter[str] = Counter()
    by_defect: dict[str, Counter[str]] = {}
    for cell in rescore["cells"]:
        if cell["excluded"]:
            counts[f"excluded:{cell['excluded']}"] += 1
            continue
        target = z[(cell["candidate_id"], cell["context_id"])]
        official, corrected = cell["official"], cell["corrected"]
        counts["cells"] += 1
        counts["official"] += official
        counts["corrected"] += corrected
        counts["z_target"] += target
        counts["z_target_not_official"] += target and not official
        counts["z_target_not_corrected"] += target and not corrected
        counts["official_not_z_target"] += official and not target
        counts["corrected_not_z_target"] += corrected and not target
        counts["corrected_on_ceiling_cell"] += cell["corrected_on_ceiling_cell"]
        if cell["defect"] and official != corrected:
            change = by_defect.setdefault(cell["defect"], Counter())
            change["gained" if corrected else "lost"] += 1
    return {
        "counts": dict(sorted(counts.items())),
        "verdict_changes_by_defect": {k: dict(v) for k, v in sorted(by_defect.items())},
    }
