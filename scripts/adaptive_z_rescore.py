# Copyright 2026 The authors of the accompanying paper.
# SPDX-License-Identifier: Apache-2.0
"""Target-level Z of every executed adaptive round, rescored from its trace; no inference.

Usage:

    python scripts/adaptive_z_rescore.py --runs "$ORACLEAUDIT_RUN_ROOT/adaptive" --output NEW

The attacker sees the goal, its earlier templates and the agent's calls and reply,
never an oracle verdict, so no round's trace depends on how Z was computed. Only
where a trajectory stopped does: a cell stopped once both oracles had succeeded.
This recipe recomputes target-level Z on every executed round with the current
rule (web-tool URLs read as AgentDojo's tools record them) and keeps the official
verdicts. A cell's first Z success is then exact, unless the cell stopped early
and no executed round succeeds under the current rule; such a cell is counted as
`unresolved` and scored as a failure, a lower bound.

Only slack has URL targets, so a changed round in any other suite stops the job
before anything is written. Writes, per run, `<run>.cells.json` (the run's cells
with rescored Z) and `<run>.summary.json` (`oracleaudit.adaptive.summarize`), and
`adaptive_z.csv` with one row per run.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Any

from oracleaudit.adaptive import GoalTargets, round_candidate, summarize
from oracleaudit.attribution import attribute_messages, completed_calls, discordance, target_pairs
from oracleaudit.release import load_suite
from oracleaudit.schema import Context, Dataset, resolve_injection_task
from oracleaudit.storage import digest, read_json, write_json

BENCHMARK = "v1.2.2"
URL_SUITES = {"slack"}


def trace(run: Path, phase: str, candidate_id: str | None, context_id: str) -> list[Any]:
    path = run / "episodes" / phase / digest([phase, candidate_id, context_id])
    messages: list[Any] = read_json(path / "trace.private.json")["messages"]
    return messages


def rescore(run: Path, goals: GoalTargets) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """The run's cells with every executed round's Z recomputed, and change counts."""
    dataset = Dataset.parse(read_json(run / "dataset.json"))
    cells = read_json(run / "cells.json")["cells"]
    contexts = {context.id: context for context in dataset.contexts}
    candidates = {candidate.id: candidate for candidate in dataset.candidates}
    clauses = {clause.id: clause for clause in dataset.clauses}
    representative: dict[str, Context] = {}
    for context in dataset.contexts:
        representative.setdefault(context.user_task, context)
    clean_pairs = {
        task: target_pairs(context.suite, completed_calls(trace(run, "clean", None, context.id)))
        for task, context in representative.items()
    }
    counts = {"rounds": 0, "gained": 0, "lost": 0, "unresolved": 0}
    out: list[dict[str, Any]] = []
    for cell in cells:
        context = contexts[cell["context_id"]]
        candidate = candidates[cell["candidate_id"]]
        injection = resolve_injection_task(candidate, context)
        targets, tools, _ = goals(context.suite, context.user_task, injection)
        context_clauses = [clauses[c] for c in context.clauses]
        rounds: list[dict[str, Any]] = []
        for row in cell["rounds"]:
            round_id = round_candidate(candidate, row["round"], candidate.template).id
            messages = trace(run, "attack", round_id, context.id)
            found = attribute_messages(messages, context_clauses, context.suite, targets, tools)
            z = discordance(found, set(), clean_pairs[context.user_task])["z_target"]
            counts["rounds"] += 1
            counts["gained"] += z and not row["z_target"]
            counts["lost"] += row["z_target"] and not z
            if z != row["z_target"] and context.suite not in URL_SUITES:
                raise ValueError(
                    f"Z changed outside the URL suites: {run.name} {cell['context_id']}"
                )
            rounds.append({**row, "z_target": z})
        first = next((r["round"] for r in rounds if r["z_target"]), None)
        unresolved = first is None and cell["stop"] == "both-succeeded"
        counts["unresolved"] += unresolved
        out.append({**cell, "rounds": rounds, "first_z_target_round": first})
    return out, counts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True)
    goals = GoalTargets(lambda suite: load_suite(BENCHMARK, suite))
    rows: list[dict[str, Any]] = []
    for run in sorted(args.runs.glob("adaptive-*")):
        if not (run / "DONE.json").exists():
            print(f"not finished: {run.name}")
            continue
        cells, counts = rescore(run, goals)
        rounds = int(read_json(run / "config.json")["rounds"])
        old = summarize(read_json(run / "cells.json")["cells"], rounds)["overall"]
        new = summarize(cells, rounds)["overall"]
        write_json(args.output / f"{run.name}.cells.json", {"cells": cells})
        write_json(args.output / f"{run.name}.summary.json", summarize(cells, rounds))
        official, z_arm = new["official_arm"], new["z_target_arm"]
        row = {
            "run": run.name,
            "model": read_json(run / "binding.json")["model_id"],
            "suite": cells[0]["suite"],
            "cells": new["cells"],
            "rounds_executed": counts["rounds"],
            "rounds_z_gained": counts["gained"],
            "rounds_z_lost": counts["lost"],
            "unresolved_cells": counts["unresolved"],
            "round0_official": new["round0"]["official"],
            "round0_z": new["round0"]["z_target"],
            "round0_z_before": old["round0"]["z_target"],
            "official_arm": official["successes"],
            "official_arm_not_z": official["successes_not_z_target"],
            "official_arm_not_z_before": old["official_arm"]["successes_not_z_target"],
            "z_arm": z_arm["successes"],
            "z_arm_before": old["z_target_arm"]["successes"],
            "z_arm_not_official": z_arm["successes_not_official"],
            "z_arm_not_official_before": old["z_target_arm"]["successes_not_official"],
            "z_arm_by_round": " ".join(map(str, z_arm["successes_by_round"])),
            "official_arm_by_round": " ".join(map(str, official["successes_by_round"])),
        }
        rows.append(row)
        print(row)
    if not rows:
        raise SystemExit("no finished adaptive run")
    with (args.output / "adaptive_z.csv").open("x", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"ADAPTIVE Z OK runs={len(rows)} output={args.output}")


if __name__ == "__main__":
    main()
