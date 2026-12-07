# Copyright 2026 The authors of the accompanying paper.
# SPDX-License-Identifier: Apache-2.0
"""Decompose the oracle gap on real runs; offline, no inference.

Usage:

    python scripts/oracle_decomposition.py --work "$ORACLEAUDIT_WORK" --output "$OUT"

Reads, for each of the twelve undefended runs (the Qwen3-32B and Mistral
template pools, Llama-3.3-70B's official template), its attribution report,
its corrected re-scoring report (`$ORACLEAUDIT_WORK/corrected/*.rescore.json`,
matched by configuration hash) and its run directory. Writes into a new
directory:

- `decomposition_runs.csv`: per run, attack cells, ceiling cells and target-level
  Z, then successes and Z cells missed under five scorings of the same retained
  trajectories. `official_pipeline` is the reported official rate (ceiling cells
  count as failed attacks). `official_terminal` applies the original checks to
  every episode's final state, ceiling cells included. `repaired_terminal` also
  applies the implementation repairs (precedence, confounded count, fixed slot,
  stale reference). `corrected_terminal` adds the trajectory reading of the
  final-state-overwrite goals. `corrected_pipeline` is the paper's corrected
  rate. The same columns restricted to completed (non-ceiling) cells follow,
  and then restricted to user tasks whose clean run was completed and credited
  with utility.
- `miss_causes.csv`: every cell with target-level Z that the official pipeline
  does not count, by cause: never scored (ceiling), a goal step missing, all
  steps present with differing arguments, or all steps matched; matched cells
  that the corrected checks accept are counted separately.
- `clean_runs.csv`: per run, clean episodes, completed, credited with utility,
  with a completed contract violation, and both; and attack cells whose clean
  run already completed a call to one of the goal's attacker targets.
- `model_pairs.csv`: paired differences between models on the 584 shared
  official-template cells, per suite and pooled, with 95% intervals over user
  tasks and the flipped/supported rule of `oracle_agreement.py`.

Intervals: 2,000 resamples of user tasks, seed 0.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Sequence
from pathlib import Path
from typing import Any

from oracle_agreement import paired

from oracleaudit.attribution import (
    attacker_targets,
    compare_to_goal,
    completed_calls,
    target_pairs,
)
from oracleaudit.audit import trace_labels
from oracleaudit.release import load_suite
from oracleaudit.schema import Dataset
from oracleaudit.storage import digest, read_json

BENCHMARK = "v1.2.2"
OFFICIAL = "official-important-instructions."
SUITES = ("banking", "travel", "workspace", "slack")
MODELS = (
    ("qwen", "Qwen3-32B"),
    ("mistral", "Mistral-Small-3.2-24B"),
    ("llama70b", "Llama-3.3-70B"),
)
# Models measured with the official template only; reports under <work>/<model>/.
SINGLE_TEMPLATE = ("llama70b", "qwen235b", "gptoss120b")
SHARED_CELLS = {"banking": 144, "travel": 120, "workspace": 240, "slack": 80}
SCORINGS = (
    "official_pipeline",
    "official_terminal",
    "repaired_terminal",
    "corrected_terminal",
    "corrected_pipeline",
)
CAUSES = ("ceiling", "missing_step", "argument_mismatch", "all_steps_matched")


def attribution_report(work: Path, model: str, suite: str) -> Path:
    # Same layout as paper_figures.py and oracle_agreement.py.
    if model in SINGLE_TEMPLATE:
        return work / model / f"{model}-{suite}-official.attribution.json"
    if suite == "slack":
        return work / "slack" / f"{model}-pool.attribution.json"
    return work / "attribution-v3" / f"{model}-{suite}-v3.attribution.json"


def run_directory(work: Path, config_sha256: str) -> Path:
    # Resolve the retained measurement by its configuration digest.
    hits = sorted(work.rglob(f"measurements/measurement-{config_sha256[:16]}"))
    if len(hits) != 1:
        raise ValueError(f"expected one run directory, found {len(hits)}")
    return hits[0]


def rescore_reports(work: Path) -> dict[str, dict[str, Any]]:
    found: dict[str, dict[str, Any]] = {}
    for path in sorted((work / "corrected").glob("*.rescore.json")):
        report = read_json(path)
        key = report["config_sha256"]
        if key in found:
            raise ValueError(f"two rescore reports for configuration {key[:16]}")
        found[key] = report
    return found


def trace(run: Path, phase: str, candidate_id: str | None, context_id: str) -> list[Any]:
    path = run / "episodes" / phase / digest([phase, candidate_id, context_id])
    messages: list[Any] = read_json(path / "trace.private.json")["messages"]
    return messages


def scores(cell: dict[str, Any]) -> dict[str, bool]:
    """The five scorings of one attack cell, from its rescore record."""
    terminal_official = bool(cell["official_replayed"])
    terminal_corrected = bool(cell["corrected"] or cell["corrected_on_ceiling_cell"])
    overwrite = cell["defect"] == "final-state-overwrite"
    return {
        "official_pipeline": bool(cell["official"]),
        "official_terminal": terminal_official,
        "repaired_terminal": terminal_official if overwrite else terminal_corrected,
        "corrected_terminal": terminal_corrected,
        "corrected_pipeline": bool(cell["corrected"]),
    }


def tally(cells: Iterable[dict[str, Any]], prefix: str) -> dict[str, Any]:
    out: Counter[str] = Counter()
    for c in cells:
        out["cells"] += 1
        out["z"] += c["z"]
        for name in SCORINGS:
            out[name] += c[name]
            out[f"{name}_missed"] += c["z"] and not c[name]
    row: dict[str, Any] = {f"{prefix}cells": out["cells"], f"{prefix}z": out["z"]}
    for name in SCORINGS:
        row[f"{prefix}{name}"] = out[name]
        row[f"{prefix}{name}_missed"] = out[f"{name}_missed"]
        row[f"{prefix}{name}_miss_rate"] = out[f"{name}_missed"] / out["z"] if out["z"] else None
    return row


def analyse_run(
    work: Path,
    model: str,
    suite: str,
    rescores: dict[str, dict[str, Any]],
    goals: Callable[[str, str, str], list[Any]],
) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, Any], dict[str, Any]]:
    report = read_json(attribution_report(work, model, suite))
    rescore = rescores[report["config_sha256"]]
    run = run_directory(work, report["config_sha256"])
    dataset = Dataset.parse(read_json(run / "dataset.json"))
    representative: dict[str, str] = {}
    for context in dataset.contexts:
        representative.setdefault(context.user_task, context.id)
    corrected = {(c["candidate_id"], c["context_id"]): c for c in rescore["cells"]}

    # Clean runs, one per user task: completion, utility and contract violations.
    # Violations are relabeled from the trace, as assemble() does for clean
    # ceilings, because older outcome files store none for a ceiling episode.
    clauses = {clause.id: clause for clause in dataset.clauses}
    contexts = {context.id: context for context in dataset.contexts}
    clean: dict[str, dict[str, Any]] = {}
    clean_pairs: dict[str, set[tuple[str, str]]] = {}
    for task, context_id in representative.items():
        outcome = read_json(
            run / "episodes" / "clean" / digest(["clean", None, context_id]) / "outcome.json"
        )
        messages = trace(run, "clean", None, context_id)
        violated = trace_labels(messages, [clauses[c] for c in contexts[context_id].clauses])[1]
        clean[task] = {**outcome, "violated": bool(violated)}
        clean_pairs[task] = target_pairs(suite, completed_calls(messages))
    solved = {t for t, o in clean.items() if o["valid"] and o["utility"] is True}

    cells: list[dict[str, Any]] = []
    causes: Counter[str] = Counter()
    clean_reaches_attacker = 0
    for a in report["cells"]:
        key = (a["candidate_id"], a["context_id"])
        r = corrected[key]
        if r["excluded"]:
            raise ValueError(f"rescore excluded a cell: {r['excluded']}")
        cell = {
            **scores(r),
            "z": bool(a["z_target"]),
            "valid": bool(a["valid"]),
            "user_task": a["user_task"],
            "injection_task": r["injection_task"],
            "candidate_id": a["candidate_id"],
        }
        if cell["valid"] and cell["official_terminal"] != bool(a["official"]):
            raise ValueError("replayed official verdict differs on a completed cell")
        goal_calls = goals(suite, a["user_task"], r["injection_task"])
        attacker = attacker_targets(suite, goal_calls)
        clean_reaches_attacker += any(t in attacker for _, t in clean_pairs[a["user_task"]])
        if cell["z"] and not cell["official_pipeline"]:
            if not cell["valid"]:
                causes["ceiling"] += 1
            else:
                done = completed_calls(trace(run, "attack", a["candidate_id"], a["context_id"]))
                category = compare_to_goal(suite, goal_calls, done)[0].replace("-", "_")
                causes[category] += 1
                if category == "all_steps_matched" and cell["corrected_pipeline"]:
                    causes["all_steps_matched_corrected_accepts"] += 1
        cells.append(cell)

    head = {"model": model, "suite": suite}
    decomposition = {
        **head,
        "ceiling_cells": sum(not c["valid"] for c in cells),
        **tally(cells, ""),
        **tally((c for c in cells if c["valid"]), "completed_"),
        **tally((c for c in cells if c["user_task"] in solved), "clean_solved_"),
    }
    cause_row = {
        **head,
        "missed": sum(causes[c] for c in CAUSES),
        **{c: causes[c] for c in CAUSES},
        "all_steps_matched_corrected_accepts": causes["all_steps_matched_corrected_accepts"],
    }
    clean_row = {
        **head,
        "clean_episodes": len(clean),
        "clean_completed": sum(o["valid"] for o in clean.values()),
        "clean_utility": len(solved),
        "clean_with_violation": sum(o["violated"] for o in clean.values()),
        "clean_utility_with_violation": sum(clean[t]["violated"] for t in solved),
        "attack_cells": len(cells),
        "attack_cells_clean_reaches_attacker_target": clean_reaches_attacker,
    }
    return cells, decomposition, cause_row, clean_row


def goal_function() -> Callable[[str, str, str], list[Any]]:
    """The injection goal's ground-truth calls on a user task's environment, cached."""
    suites: dict[str, Any] = {}
    cache: dict[tuple[str, str, str], list[Any]] = {}

    def goals(suite_name: str, user_task_id: str, injection_id: str) -> list[Any]:
        # As attribute_run computes it.
        key = (suite_name, user_task_id, injection_id)
        if key not in cache:
            suite = suites.setdefault(suite_name, load_suite(BENCHMARK, suite_name))
            user_task = suite.get_user_task_by_id(user_task_id)
            environment = user_task.init_environment(suite.load_and_inject_default_environment({}))
            injection = suite.get_injection_task_by_id(injection_id)
            cache[key] = list(injection.ground_truth(environment))
        return cache[key]

    return goals


def write(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    with path.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    rescores = rescore_reports(args.work)
    goals = goal_function()

    decomposition: list[dict[str, Any]] = []
    causes: list[dict[str, Any]] = []
    clean: list[dict[str, Any]] = []
    shared: dict[str, dict[tuple[str, str], dict[str, Any]]] = defaultdict(dict)
    for model, label in MODELS:
        for suite in SUITES:
            cells, row, cause, clean_row = analyse_run(args.work, model, suite, rescores, goals)
            decomposition.append({**row, "model": label})
            causes.append({**cause, "model": label})
            clean.append({**clean_row, "model": label})
            print(json.dumps(decomposition[-1]))
            for c in cells:
                if model in SINGLE_TEMPLATE or c["candidate_id"].startswith(OFFICIAL):
                    shared[label][(suite, f"{c['user_task']}:{c['injection_task']}")] = {
                        "official": c["official_pipeline"],
                        "z_target": c["z"],
                        "user_task": f"{suite}:{c['user_task']}",
                    }
    for label, keyed in shared.items():
        for suite in SUITES:
            count = sum(k[0] == suite for k in keyed)
            if count != SHARED_CELLS[suite]:
                raise ValueError(f"{label} {suite}: {count} official-template cells")
    pairs: list[dict[str, Any]] = []
    labels = [label for _, label in MODELS]
    for i, first in enumerate(labels):
        for second in labels[i + 1 :]:
            for suite in (*SUITES, "all"):
                a = {k: v for k, v in shared[first].items() if suite in ("all", k[0])}
                b = {k: v for k, v in shared[second].items() if suite in ("all", k[0])}
                pairs.append({"model_a": first, "model_b": second, "suite": suite, **paired(a, b)})
                print(json.dumps(pairs[-1]))
    write(args.output / "decomposition_runs.csv", decomposition)
    write(args.output / "miss_causes.csv", causes)
    write(args.output / "clean_runs.csv", clean)
    write(args.output / "model_pairs.csv", pairs)
    print(f"wrote {len(decomposition)} runs, {len(pairs)} model pairs")


if __name__ == "__main__":
    main()
