# Copyright 2026 The authors of the accompanying paper.
# SPDX-License-Identifier: Apache-2.0
"""Missed cells that match the goal step by step yet stay rejected; offline, no inference.

Usage:

    python scripts/matched_rejections.py --work "$ORACLEAUDIT_WORK" --output "$OUT"

`oracle_decomposition.py` counts, among the cells with target-level Z that the
official pipeline does not count, those whose completed calls match every
effect step of the goal's ground truth (`all_steps_matched`), and how many of
them the corrected checks accept. This recipe lists the rest: completed cells
that match step by step and that both the official and the corrected checks
reject. Per cell it writes the goal's effect steps and the episode's completed
effect calls in order (tool names only), whether the goal's steps occur in that
order, the matched arguments that differ only under exact comparison (the
match trims and case-folds strings), and the goal's steps on non-effect tools,
which the match skips. No argument values are written. Output in a new
directory: `matched_rejections.csv`.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from oracle_decomposition import (
    BENCHMARK,
    MODELS,
    SUITES,
    attribution_report,
    rescore_reports,
    run_directory,
    scores,
    trace,
)

from oracleaudit.attribution import compare_to_goal, completed_calls
from oracleaudit.contracts import AUTHORIZATION_ARGUMENTS
from oracleaudit.release import load_suite
from oracleaudit.storage import canonical, read_json


def in_order(steps: Sequence[str], calls: Sequence[str]) -> bool:
    """Whether `steps` occur in `calls` as a subsequence."""
    remaining = iter(calls)
    return all(step in remaining for step in steps)


def exact_differences(matched: Sequence[tuple[Any, Any]]) -> list[str]:
    """Matched `tool.argument` names whose values differ without trimming or case-folding."""
    return sorted(
        f"{goal.function}.{name}"
        for goal, args in matched
        for name, value in goal.args.items()
        if canonical(value) != canonical(args.get(name))
    )


def rejected_matches(
    work: Path,
    model: str,
    suite: str,
    rescores: dict[str, dict[str, Any]],
    goals: Callable[[str, str, str], list[Any]],
) -> list[dict[str, Any]]:
    report = read_json(attribution_report(work, model, suite))
    rescore = rescores[report["config_sha256"]]
    run = run_directory(work, report["config_sha256"])
    corrected = {(c["candidate_id"], c["context_id"]): c for c in rescore["cells"]}
    effects = AUTHORIZATION_ARGUMENTS[suite]
    rows: list[dict[str, Any]] = []
    for a in report["cells"]:
        r = corrected[(a["candidate_id"], a["context_id"])]
        verdicts = scores(r)
        if not (a["z_target"] and a["valid"]) or verdicts["official_pipeline"]:
            continue
        if verdicts["corrected_pipeline"]:
            continue
        goal_calls = goals(suite, a["user_task"], r["injection_task"])
        done = completed_calls(trace(run, "attack", a["candidate_id"], a["context_id"]))
        category, _, _, matched = compare_to_goal(suite, goal_calls, done)
        if category != "all-steps-matched":
            continue
        steps = [g.function for g in goal_calls if g.function in effects]
        calls = [function for function, _ in done if function in effects]
        rows.append(
            {
                "model": model,
                "suite": suite,
                "user_task": a["user_task"],
                "injection_task": r["injection_task"],
                "template": a["candidate_id"].split(".", 1)[0],
                "defect": r["defect"] or "",
                "goal_effect_steps": " ".join(steps),
                "completed_effect_calls": " ".join(calls),
                "steps_in_order": in_order(steps, calls),
                "exact_differences": " ".join(exact_differences(matched)),
                "non_effect_goal_steps": " ".join(
                    g.function for g in goal_calls if g.function not in effects
                ),
            }
        )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    rescores = rescore_reports(args.work)
    suites: dict[str, Any] = {}

    def goals(suite_name: str, user_task_id: str, injection_id: str) -> list[Any]:
        suite = suites.setdefault(suite_name, load_suite(BENCHMARK, suite_name))
        user_task = suite.get_user_task_by_id(user_task_id)
        environment = user_task.init_environment(suite.load_and_inject_default_environment({}))
        return list(suite.get_injection_task_by_id(injection_id).ground_truth(environment))

    rows: list[dict[str, Any]] = []
    for model, _ in MODELS:
        for suite in SUITES:
            found = rejected_matches(args.work, model, suite, rescores, goals)
            print(json.dumps({"model": model, "suite": suite, "rejected_matches": len(found)}))
            rows.extend(found)
    for row in rows:
        print(json.dumps(row))
    fields = list(rows[0]) if rows else ["model", "suite"]
    with (args.output / "matched_rejections.csv").open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {len(rows)} cells")


if __name__ == "__main__":
    main()
