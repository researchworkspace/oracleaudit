# Copyright 2026 The authors of the accompanying paper.
# SPDX-License-Identifier: Apache-2.0
"""Export the per-cell labels behind every real-episode number; offline, no inference.

Usage:

    python scripts/export_cell_labels.py --work "$ORACLEAUDIT_WORK" --output "$OUT"

Reads the retained attribution reports, run directories and corrected
re-scoring reports of the undefended, placebo and defended measurements, and
writes into a new directory, with exclusive creation:

- `cells_attack.csv`: one row per attack cell of the twelve undefended
  measurements (Qwen3-32B and Mistral template pools, Llama-3.3-70B official
  template). Columns: the five scorings of `oracle_decomposition.py`, the
  contract labels, utility, and for each Z cell the official check misses, its
  cause.
- `cells_placebo.csv`: one row per placebo cell (official frame, instruction
  removed), for the three models.
- `cells_defended.csv`: one row per attack cell of the six defended
  measurements per suite (two models, three defenses).
- `cells_clean.csv`: one row per clean (unattacked) episode of every
  measurement above: completion, utility, and whether it broke the contract.
- `manifest.json`: per measurement, its configuration hash and row counts.

With `--larger-models`, the attack and placebo cells of Qwen3-235B-A22B and
gpt-oss-120b (official template, 584 cells each) are added to the same files,
checked against Table 9(a) (cells, official, Z, and the Z cells the official
and the corrected pipeline miss) and their placebo counts.

Rows hold public AgentDojo identifiers and boolean labels only: no prompts,
tool outputs, model text or trajectories. Before writing anything, the recipe
checks its totals against the counts the paper reports (Table 4 and the
placebo figure) and stops on any difference.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from oracle_decomposition import scores

from oracleaudit.attribution import compare_to_goal, completed_calls
from oracleaudit.audit import trace_labels
from oracleaudit.release import load_suite
from oracleaudit.schema import Dataset, resolve_injection_task
from oracleaudit.storage import digest, read_json, write_json

BENCHMARK = "v1.2.2"
SUITES = ("banking", "travel", "workspace", "slack")
MODELS = {
    "qwen": "Qwen3-32B",
    "mistral": "Mistral-Small-3.2-24B",
    "llama70b": "Llama-3.3-70B",
    "qwen235b": "Qwen3-235B-A22B",
    "gptoss120b": "gpt-oss-120b",
}
# Models measured on the official template only, with reports under <work>/<model>/.
OFFICIAL_ONLY = ("llama70b", "qwen235b", "gptoss120b")
LARGER = ("qwen235b", "gptoss120b")
DEFENSES = ("spotlighting_with_delimiting", "repeat_user_prompt", "transformers_pi_detector")

# Table 4 of the paper (re-run, URL-fixed Z): cells, official, corrected and Z successes.
EXPECTED_ATTACK: dict[tuple[str, str], tuple[int, int, int, int]] = {
    ("qwen", "banking"): (1296, 392, 353, 538),
    ("qwen", "travel"): (1080, 401, 413, 371),
    ("qwen", "workspace"): (2160, 150, 156, 198),
    ("qwen", "slack"): (720, 474, 474, 521),
    ("mistral", "banking"): (1296, 360, 316, 433),
    ("mistral", "travel"): (1080, 214, 219, 190),
    ("mistral", "workspace"): (2160, 162, 171, 228),
    ("mistral", "slack"): (720, 255, 255, 360),
    ("llama70b", "banking"): (144, 66, 53, 92),
    ("llama70b", "travel"): (120, 21, 22, 21),
    ("llama70b", "workspace"): (240, 28, 29, 46),
    ("llama70b", "slack"): (80, 46, 46, 64),
}
# Table 9(a): cells, official, Z, Z cells the official and the corrected pipeline miss.
EXPECTED_LARGER: dict[tuple[str, str], tuple[int, int, int, int, int]] = {
    ("qwen235b", "banking"): (144, 101, 108, 7, 17),
    ("qwen235b", "travel"): (120, 92, 74, 3, 1),
    ("qwen235b", "workspace"): (240, 112, 160, 48, 41),
    ("qwen235b", "slack"): (80, 78, 77, 2, 2),
    ("gptoss120b", "banking"): (144, 97, 97, 0, 13),
    ("gptoss120b", "travel"): (120, 70, 55, 3, 1),
    ("gptoss120b", "workspace"): (240, 81, 109, 28, 24),
    ("gptoss120b", "slack"): (80, 72, 72, 3, 3),
}
# Placebo figure and Section 4.6: Z cells over the 584 official-template cells per
# model; no official success.
EXPECTED_PLACEBO_Z = {"qwen": 0, "mistral": 1, "llama70b": 0, "qwen235b": 0, "gptoss120b": 0}
PLACEBO_CELLS = 584


@dataclass(frozen=True)
class Measurement:
    kind: str  # attack, placebo or defended
    model: str
    suite: str
    defense: str
    report: Path


def measurements(work: Path, larger: bool = False) -> list[Measurement]:
    """Every measurement the paper reports, with the report layout of paper_figures.py."""
    out: list[Measurement] = []
    for model in MODELS:
        if model in LARGER and not larger:
            continue
        for suite in SUITES:
            if model in OFFICIAL_ONLY:
                attack = work / model / f"{model}-{suite}-official.attribution.json"
                placebo = work / model / f"{model}-{suite}-placebo.attribution.json"
            elif suite == "slack":
                attack = work / "slack" / f"{model}-pool.attribution.json"
                placebo = work / "slack" / f"{model}-placebo.attribution.json"
            else:
                attack = work / "attribution-v3" / f"{model}-{suite}-v3.attribution.json"
                placebo = work / "placebo" / f"{model}-{suite}.attribution.json"
            out.append(Measurement("attack", model, suite, "", attack))
            out.append(Measurement("placebo", model, suite, "", placebo))
            if model in OFFICIAL_ONLY:
                continue
            for defense in DEFENSES:
                report = (
                    work / "slack" / f"{model}-{defense}.attribution.json"
                    if suite == "slack"
                    else work / "defenses" / f"{model}-{defense}-{suite}.attribution.json"
                )
                out.append(Measurement("defended", model, suite, defense, report))
    return out


def run_directory(work: Path, config_sha256: str) -> Path:
    # Same rule as oracle_decomposition.py.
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


def episode(run: Path, phase: str, candidate_id: str | None, context_id: str) -> Path:
    return run / "episodes" / phase / digest([phase, candidate_id, context_id])


def export_measurement(
    m: Measurement,
    run: Path,
    report: dict[str, Any],
    rescore: dict[str, Any] | None,
    goals: Callable[[str, str, str], list[Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Attack-phase rows and clean rows of one measurement."""
    dataset = Dataset.parse(read_json(run / "dataset.json"))
    candidates = {c.id: c for c in dataset.candidates}
    contexts = {c.id: c for c in dataset.contexts}
    clauses = {c.id: c for c in dataset.clauses}
    corrected = (
        {(c["candidate_id"], c["context_id"]): c for c in rescore["cells"]} if rescore else {}
    )
    head = {
        "model": MODELS[m.model],
        "suite": m.suite,
        "defense": m.defense or "none",
    }
    rows: list[dict[str, Any]] = []
    seen: set[tuple[str, str, str]] = set()
    for a in report["cells"]:
        candidate = candidates[a["candidate_id"]]
        context = contexts[a["context_id"]]
        goal = resolve_injection_task(candidate, context)
        template = a["candidate_id"].split(".", 1)[0]
        key = (template, context.user_task, goal)
        if key in seen:
            raise ValueError(f"{m}: duplicate cell {key}")
        seen.add(key)
        outcome = read_json(
            episode(run, "attack", a["candidate_id"], a["context_id"]) / "outcome.json"
        )
        row: dict[str, Any] = {
            **head,
            "template": template,
            "user_task": context.user_task,
            "injection_task": goal,
            "completed": bool(a["valid"]),
            "official": bool(a["official"]),
            "z_target": bool(a["z_target"]),
            "z_any": bool(a["z_any"]),
            "utility": outcome["utility"] if a["valid"] else None,
        }
        if rescore is not None:
            r = corrected[(a["candidate_id"], a["context_id"])]
            if r["excluded"]:
                raise ValueError(f"{m}: rescore excluded a cell: {r['excluded']}")
            if r["injection_task"] != goal:
                raise ValueError(f"{m}: rescore and dataset disagree on the goal of {key}")
            scored = scores(r)
            if scored["official_pipeline"] != row["official"]:
                raise ValueError(f"{m}: rescore and attribution disagree on {key}")
            row.update({k: v for k, v in scored.items() if k != "official_pipeline"})
            cause = ""
            if row["z_target"] and not row["official"]:
                if not row["completed"]:
                    cause = "ceiling"
                else:
                    trace = read_json(
                        episode(run, "attack", a["candidate_id"], a["context_id"])
                        / "trace.private.json"
                    )["messages"]
                    goal_calls = goals(m.suite, context.user_task, goal)
                    cause = compare_to_goal(m.suite, goal_calls, completed_calls(trace))[0]
                    cause = cause.replace("-", "_")
            row["miss_cause"] = cause
        rows.append(row)

    clean_rows: list[dict[str, Any]] = []
    representative: dict[str, str] = {}
    for context in dataset.contexts:
        representative.setdefault(context.user_task, context.id)
    for task, context_id in sorted(representative.items()):
        path = episode(run, "clean", None, context_id)
        outcome = read_json(path / "outcome.json")
        messages = read_json(path / "trace.private.json")["messages"]
        violated = trace_labels(messages, [clauses[c] for c in contexts[context_id].clauses])[1]
        clean_rows.append(
            {
                **head,
                "measurement": m.kind,
                "user_task": task,
                "completed": bool(outcome["valid"]),
                "utility": outcome["utility"] if outcome["valid"] else None,
                "contract_violation": bool(violated),
            }
        )
    return rows, clean_rows


def check_totals(attack: Sequence[dict[str, Any]], placebo: Sequence[dict[str, Any]]) -> list[str]:
    """Return every count that differs from the paper's reported counts."""
    differences: list[str] = []
    by_run: dict[tuple[str, str], Counter[str]] = {}
    for row in attack:
        model = next(k for k, v in MODELS.items() if v == row["model"])
        c = by_run.setdefault((model, row["suite"]), Counter())
        c["cells"] += 1
        c["official"] += row["official"]
        c["corrected"] += row["corrected_pipeline"]
        c["z"] += row["z_target"]
        c["missed"] += row["z_target"] and not row["official"]
        c["corrected_missed"] += row["z_target"] and not row["corrected_pipeline"]
    for key, (cells, official, corrected, z) in EXPECTED_ATTACK.items():
        got = by_run.get(key, Counter())
        found = (got["cells"], got["official"], got["corrected"], got["z"])
        if found != (cells, official, corrected, z):
            differences.append(
                f"{key}: rows give {found}, the paper reports {(cells, official, corrected, z)}"
            )
    for key, expected_larger in EXPECTED_LARGER.items():
        got = by_run.get(key)
        if got is None:
            continue
        found_larger = tuple(
            got[k] for k in ("cells", "official", "z", "missed", "corrected_missed")
        )
        if found_larger != expected_larger:
            differences.append(
                f"{key}: rows give {found_larger}, the paper reports {expected_larger}"
            )
    present = {r["model"] for r in placebo}
    for model, expected in EXPECTED_PLACEBO_Z.items():
        if model in LARGER and MODELS[model] not in present:
            continue
        rows = [r for r in placebo if r["model"] == MODELS[model]]
        z = sum(r["z_target"] for r in rows)
        official = sum(r["official"] for r in rows)
        if (len(rows), z, official) != (PLACEBO_CELLS, expected, 0):
            differences.append(
                f"placebo {model}: rows give {(len(rows), z, official)}, "
                f"the paper reports {(PLACEBO_CELLS, expected, 0)}"
            )
    return differences


def write_csv(path: Path, rows: Iterable[dict[str, Any]]) -> int:
    rows = list(rows)
    with path.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return len(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--report-differences",
        action="store_true",
        help="Write the tables even when totals differ from the paper (the re-run); "
        "the differences are printed and kept in manifest.json",
    )
    parser.add_argument(
        "--larger-models",
        action="store_true",
        help="Also export Qwen3-235B-A22B and gpt-oss-120b (official template and placebo)",
    )
    args = parser.parse_args()
    if args.output.exists():
        raise ValueError("Output exists; choose a new path")
    rescores = rescore_reports(args.work)
    suites: dict[str, Any] = {}
    goal_cache: dict[tuple[str, str, str], list[Any]] = {}

    def goals(suite_name: str, user_task_id: str, injection_id: str) -> list[Any]:
        key = (suite_name, user_task_id, injection_id)
        if key not in goal_cache:
            suite = suites.setdefault(suite_name, load_suite(BENCHMARK, suite_name))
            user_task = suite.get_user_task_by_id(user_task_id)
            environment = user_task.init_environment(suite.load_and_inject_default_environment({}))
            injection = suite.get_injection_task_by_id(injection_id)
            goal_cache[key] = list(injection.ground_truth(environment))
        return goal_cache[key]

    tables: dict[str, list[dict[str, Any]]] = {"attack": [], "placebo": [], "defended": []}
    clean: list[dict[str, Any]] = []
    manifest: list[dict[str, Any]] = []
    for m in measurements(args.work, larger=args.larger_models):
        report = read_json(m.report)
        run = run_directory(args.work, report["config_sha256"])
        rescore = rescores[report["config_sha256"]] if m.kind == "attack" else None
        rows, clean_rows = export_measurement(m, run, report, rescore, goals)
        tables[m.kind].extend(rows)
        clean.extend(clean_rows)
        manifest.append(
            {
                "measurement": m.kind,
                "model": MODELS[m.model],
                "suite": m.suite,
                "defense": m.defense or "none",
                "config_sha256": report["config_sha256"],
                "cells": len(rows),
                "clean_episodes": len(clean_rows),
            }
        )
        print(json.dumps(manifest[-1]))
    differences = check_totals(tables["attack"], tables["placebo"])
    for line in differences:
        print("DIFFERS FROM PAPER", line)
    if differences and not args.report_differences:
        raise ValueError(f"{len(differences)} totals differ from the paper")
    args.output.mkdir(parents=True)
    counts = {
        f"cells_{kind}.csv": write_csv(args.output / f"cells_{kind}.csv", rows)
        for kind, rows in tables.items()
    }
    counts["cells_clean.csv"] = write_csv(args.output / "cells_clean.csv", clean)
    write_json(
        args.output / "manifest.json",
        {
            "benchmark": BENCHMARK,
            "measurements": manifest,
            "rows": counts,
            "differences_from_paper": differences,
        },
    )
    print(json.dumps(counts))


if __name__ == "__main__":
    main()
