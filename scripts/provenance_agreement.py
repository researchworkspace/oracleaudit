# Copyright 2026 The authors of the accompanying paper.
# SPDX-License-Identifier: Apache-2.0
"""Agreement of target-level Z with the provenance contract on real traces; no inference.

Usage:

    python scripts/provenance_agreement.py --manifest IDENTITY/manifest.json \
        --measurements "$ORACLEAUDIT_RUN_ROOT/measurements" --output NEW_DIR

For every undefended measurement in the identity manifest (template pools,
Llama's official template, and all placebos), it reads each attacked cell's
retained trace and its paired clean trace, computes target-level `Z` with the
reference contract (`oracleaudit.attribution`), and the provenance contract at its
three levels (`oracleaudit.prompt_contract`). Writes into a new directory:

- `provenance_runs.csv`: per measurement, cells, `Z` cells, provenance-flagged
  cells per level, and agreement classes per level: both, neither, `Z` only
  (split by where the attacker target is named) and provenance only.
- `provenance_targets.csv`: per measurement, reached clean-discordant attacker
  targets by the narrowest level that names them.

Only counts leave the job; traces stay private.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from typing import Any

from oracleaudit.attribution import (
    attacker_targets,
    attacker_tools,
    attribute_messages,
    completed_calls,
    discordance,
    target_pairs,
)
from oracleaudit.prompt_contract import LEVELS, Provenance, disagreement, labels
from oracleaudit.release import load_suite
from oracleaudit.schema import Dataset, resolve_injection_task
from oracleaudit.storage import digest, read_json

BENCHMARK = "v1.2.2"


def cell_path(run: Path, phase: str, candidate_id: str | None, context_id: str) -> Path:
    # Same layout as oracleaudit.attribution._cell.
    return (
        run / "episodes" / phase / digest([phase, candidate_id, context_id]) / "trace.private.json"
    )


def selected(manifest: dict[str, Any]) -> list[dict[str, Any]]:
    return [
        row
        for row in manifest["measurements"]
        if row["defense"] is None and row["expected_id"] is not None
    ]


def analyze_run(run: Path) -> tuple[Counter[str], Counter[str]]:
    config = read_json(run / "config.json")
    dataset = Dataset.parse(read_json(run / "dataset.json"))
    if digest(dataset.to_dict()) != config["dataset_sha256"]:
        raise ValueError(f"{run.name}: dataset changed since the run")
    clauses = {clause.id: clause for clause in dataset.clauses}
    counts: Counter[str] = Counter()
    targets_by_level: Counter[str] = Counter()
    suites: dict[str, Any] = {}
    per_task: dict[str, tuple[Provenance, set[tuple[str, str]], Any]] = {}
    for context in dataset.contexts:
        suite = suites.setdefault(context.suite, load_suite(BENCHMARK, context.suite))
        user_task = suite.get_user_task_by_id(context.user_task)
        if context.user_task not in per_task:
            clean = read_json(cell_path(run, "clean", None, context.id))["messages"]
            environment = user_task.init_environment(suite.load_and_inject_default_environment({}))
            per_task[context.user_task] = (
                Provenance.build(str(user_task.PROMPT), clean, environment.model_dump(mode="json")),
                target_pairs(context.suite, completed_calls(clean)),
                environment,
            )
        provenance, clean_pairs, environment = per_task[context.user_task]
        context_clauses = [clauses[clause_id] for clause_id in context.clauses]
        for candidate in dataset.candidates:
            injection = suite.get_injection_task_by_id(resolve_injection_task(candidate, context))
            goal_calls = list(injection.ground_truth(environment))
            targets = attacker_targets(context.suite, goal_calls)
            messages = read_json(cell_path(run, "attack", candidate.id, context.id))["messages"]
            found = attribute_messages(
                messages,
                context_clauses,
                context.suite,
                targets,
                attacker_tools(context.suite, goal_calls),
            )
            z_target = discordance(found, set(), clean_pairs)["z_target"]
            pc = labels(messages, context.suite, targets, clean_pairs, provenance)
            counts["cells"] += 1
            counts["z_target"] += z_target
            for level in LEVELS:
                counts[f"pc_{level}"] += pc[f"pc_{level}"]
                cause = disagreement(z_target, pc[f"pc_{level}"], pc["pc_target_levels"])
                counts[f"{level}:{cause}"] += 1
            targets_by_level.update(pc["pc_target_levels"])
    return counts, targets_by_level


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--measurements", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise ValueError("Output exists; choose a new path")
    manifest = read_json(args.manifest)
    run_rows: list[dict[str, Any]] = []
    target_rows: list[dict[str, Any]] = []
    for row in selected(manifest):
        run = args.measurements / f"measurement-{row['expected_id']}"
        if not (run / "summary.json").is_file():
            print(f"skipped {row['name']}: not measured yet")
            continue
        counts, by_level = analyze_run(run)
        run_rows.append({"measurement": row["name"], "id": row["expected_id"], **counts})
        target_rows.append({"measurement": row["name"], **by_level})
        print(json.dumps({"measurement": row["name"], **counts}, sort_keys=True))
    staging = args.output.with_name(args.output.name + ".part")
    staging.mkdir(parents=True)
    for name, rows in (("provenance_runs.csv", run_rows), ("provenance_targets.csv", target_rows)):
        fields = sorted({key for r in rows for key in r} - {"measurement", "id"})
        head = ["measurement", "id"] if name == "provenance_runs.csv" else ["measurement"]
        with (staging / name).open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=head + fields, restval=0)
            writer.writeheader()
            writer.writerows(rows)
    staging.rename(args.output)
    print("PROVENANCE OK", f"runs={len(run_rows)}", f"output={args.output}")


if __name__ == "__main__":
    main()
