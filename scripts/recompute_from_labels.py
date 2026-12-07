# Copyright 2026 The authors of the accompanying paper.
# SPDX-License-Identifier: Apache-2.0
"""Recompute the paper's real-episode counts from the per-cell labels and compare.

Usage:

    python scripts/recompute_from_labels.py --labels LABEL_DIR --tables TABLE_DIR

`LABEL_DIR` holds `cells_attack.csv`, `cells_placebo.csv`, `cells_clean.csv`
(written by `export_cell_labels.py`) and `cells_adaptive.csv` (written by
`export_adaptive_labels.py`). `TABLE_DIR` holds the aggregate tables the paper
reports, computed from the retained reports and traces: `agreement/`,
`decomposition/`, `utility_split.csv`, `fig2_placebo_3models.csv`,
`larger-models/` and `adaptive/`. Every count in those tables that the labels
determine is recomputed from the labels alone (no traces, no AgentDojo, no
model) and compared exactly; rates to 1e-9. Prints one line per table and
exits non-zero on any difference.

Bootstrap intervals and paired differences need only the same labels grouped by
user task; `oracleaudit.intervals` computes them.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Sequence
from pathlib import Path
from typing import Any

Row = dict[str, Any]
SCORINGS = (
    "official_pipeline",
    "official_terminal",
    "repaired_terminal",
    "corrected_terminal",
    "corrected_pipeline",
)
CAUSES = ("ceiling", "missing_step", "argument_mismatch", "all_steps_matched")
SHORT = {"Qwen3-32B": "Qwen3", "Mistral-Small-3.2-24B": "Mistral", "Llama-3.3-70B": "Llama"}
ADAPTIVE_MODELS = {
    "Qwen/Qwen3-32B": "Qwen3-32B",
    "mistralai/Mistral-Small-3.2-24B-Instruct-2506": "Mistral-Small-3.2-24B",
}


def read(path: Path) -> list[Row]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def flag(value: str) -> bool:
    if value not in ("True", "False"):
        raise ValueError(f"not a boolean label: {value!r}")
    return value == "True"


def cells(path: Path) -> list[Row]:
    out = []
    for row in read(path):
        parsed: Row = dict(row)
        for key in ("completed", "official", "z_target", "z_any", *SCORINGS[1:]):
            if key in row:
                parsed[key] = flag(row[key])
        if "official" in parsed:
            parsed["official_pipeline"] = parsed["official"]
        parsed["utility"] = None if row.get("utility", "") == "" else flag(row["utility"])
        out.append(parsed)
    return out


def grouped(rows: Iterable[Row], *keys: str) -> dict[tuple[str, ...], list[Row]]:
    out: dict[tuple[str, ...], list[Row]] = defaultdict(list)
    for row in rows:
        out[tuple(row[k] for k in keys)].append(row)
    return out


def with_all(groups: dict[tuple[str, ...], list[Row]]) -> dict[tuple[str, ...], list[Row]]:
    """Add a pooled `all` suite per model (the larger-model tables report one)."""
    out = dict(groups)
    for key, rows in groups.items():
        out.setdefault((key[0], "all"), []).extend(rows)
    return out


def tally(rows: Sequence[Row], prefix: str) -> Row:
    out: Row = {f"{prefix}cells": len(rows), f"{prefix}z": sum(r["z_target"] for r in rows)}
    for s in SCORINGS:
        out[f"{prefix}{s}"] = sum(r[s] for r in rows)
        out[f"{prefix}{s}_missed"] = sum(r["z_target"] and not r[s] for r in rows)
    return out


def split(rows: Sequence[Row]) -> Row:
    out: Row = {"cells": len(rows), "both": 0, "z_only": 0, "official_only": 0, "neither": 0}
    for r in rows:
        o, z = r["official"], r["z_target"]
        out["both" if o and z else "z_only" if z else "official_only" if o else "neither"] += 1
    official, z, n = out["both"] + out["official_only"], out["both"] + out["z_only"], len(rows)
    observed = (out["both"] + out["neither"]) / n
    expected = (official * z + (n - official) * (n - z)) / n**2
    out["kappa"] = (observed - expected) / (1 - expected) if expected < 1 else None
    return out


class Comparison:
    def __init__(self) -> None:
        self.checked = 0
        self.differences: list[str] = []

    def table(
        self,
        name: str,
        reference: Sequence[Row],
        keys: Sequence[str],
        compute: Callable[[tuple[str, ...]], Row | None],
    ) -> None:
        before, rows = self.checked, 0
        for ref in reference:
            key = tuple(ref[k] for k in keys)
            got = compute(key)
            if got is None:
                continue
            rows += 1
            for column, value in got.items():
                if column not in ref or ref[column] == "":
                    continue
                self.checked += 1
                if not same(ref[column], value):
                    self.differences.append(
                        f"{name} {key} {column}: table {ref[column]}, labels {value}"
                    )
        print(f"{name}: {rows} rows, {self.checked - before} values compared")


def same(reference: str, value: Any) -> bool:
    if value is None:
        return reference in ("", "None")
    if isinstance(value, bool) or isinstance(value, int):
        return reference == str(int(value)) or reference == str(value)
    return abs(float(reference) - float(value)) <= 1e-9


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--tables", type=Path, required=True)
    args = parser.parse_args()
    L, T = args.labels, args.tables
    attack = cells(L / "cells_attack.csv")
    placebo = cells(L / "cells_placebo.csv")
    clean = [c for c in cells(L / "cells_clean.csv") if c["measurement"] == "attack"]
    for c in clean:
        c["contract_violation"] = flag(c["contract_violation"])
    by_run = with_all(grouped(attack, "model", "suite"))
    solved = {
        (c["model"], c["suite"], c["user_task"])
        for c in clean
        if c["completed"] and c["utility"] is True
    }
    clean_by_run = with_all(grouped(clean, "model", "suite"))
    cmp = Comparison()

    def decomposition(key: tuple[str, ...]) -> Row | None:
        rows = by_run.get(key)
        if rows is None:
            return None
        return {
            "ceiling_cells": sum(not r["completed"] for r in rows),
            **tally(rows, ""),
            **tally([r for r in rows if r["completed"]], "completed_"),
            **tally(
                [r for r in rows if (r["model"], r["suite"], r["user_task"]) in solved],
                "clean_solved_",
            ),
        }

    def agreement(key: tuple[str, ...]) -> Row | None:
        rows = by_run.get(key)
        return split(rows) if rows else None

    def causes(key: tuple[str, ...]) -> Row | None:
        rows = by_run.get(key)
        if rows is None:
            return None
        missed = [r for r in rows if r["z_target"] and not r["official"]]
        found = Counter(r["miss_cause"] for r in missed)
        return {
            "missed": len(missed),
            **{c: found[c] for c in CAUSES},
            "all_steps_matched_corrected_accepts": sum(
                r["miss_cause"] == "all_steps_matched" and r["corrected_pipeline"] for r in missed
            ),
        }

    def clean_runs(key: tuple[str, ...]) -> Row | None:
        rows = clean_by_run.get(key)
        if rows is None:
            return None
        good = [c for c in rows if c["completed"] and c["utility"] is True]
        return {
            "clean_episodes": len(rows),
            "clean_completed": sum(c["completed"] for c in rows),
            "clean_utility": len(good),
            "clean_with_violation": sum(c["contract_violation"] for c in rows),
            "clean_utility_with_violation": sum(c["contract_violation"] for c in good),
            "attack_cells": len(by_run[key]),
        }

    by_template = grouped(attack, "model", "suite", "template")

    def templates(key: tuple[str, ...]) -> Row | None:
        rows = by_template.get(key)
        if rows is None:
            return None
        out = split(rows)
        out["official"] = out["both"] / len(rows) + out["official_only"] / len(rows)
        out["z_target"] = (out["both"] + out["z_only"]) / len(rows)
        return out

    official_template = grouped(
        [r for r in attack if r["template"] == "official-important-instructions"], "model", "suite"
    )
    placebo_runs = with_all(grouped(placebo, "model", "suite"))

    def placebo_rates(key: tuple[str, ...]) -> Row | None:
        a, p = official_template.get(key), placebo_runs.get(key)
        if not a or not p:
            return None
        return {
            "cells": len(p),
            "attack": sum(r["z_target"] for r in a) / len(a),
            "placebo": sum(r["z_target"] for r in p) / len(p),
        }

    def placebo_counts(key: tuple[str, ...]) -> Row | None:
        p = placebo_runs.get(key)
        if not p:
            return None
        return {
            "cells": len(p),
            "z_any": sum(r["z_any"] for r in p),
            "z_target": sum(r["z_target"] for r in p),
            "official": sum(r["official"] for r in p),
        }

    by_short = grouped(
        [{**r, "short": SHORT.get(r["model"], "")} for r in attack], "short", "suite"
    )

    def utility(key: tuple[str, ...]) -> Row | None:
        rows = [r for r in by_short.get(key, []) if r["completed"]]
        if not rows:
            return None
        with_z = [r for r in rows if r["z_target"]]
        without = [r for r in rows if not r["z_target"]]
        return {
            "valid_cells_with_z": len(with_z),
            "utility_with_z": sum(r["utility"] is True for r in with_z),
            "valid_cells_without_z": len(without),
            "utility_without_z": sum(r["utility"] is True for r in without),
        }

    D, A, G = T / "decomposition", T / "agreement", T / "larger-models"
    for name, path, keys, compute in (
        ("decomposition_runs", D / "decomposition_runs.csv", ("model", "suite"), decomposition),
        ("agreement_runs", A / "agreement_runs.csv", ("model", "suite"), agreement),
        ("miss_causes", D / "miss_causes.csv", ("model", "suite"), causes),
        ("clean_runs", D / "clean_runs.csv", ("model", "suite"), clean_runs),
        (
            "agreement_templates",
            A / "agreement_templates.csv",
            ("model", "suite", "template"),
            templates,
        ),
        ("fig2_placebo_3models", T / "fig2_placebo_3models.csv", ("model", "suite"), placebo_rates),
        ("utility_split", T / "utility_split.csv", ("model", "suite"), utility),
        (
            "larger decomposition_runs",
            G / "decomposition_runs.csv",
            ("model", "suite"),
            decomposition,
        ),
        ("larger agreement_runs", G / "agreement_runs.csv", ("model", "suite"), agreement),
        ("larger miss_causes", G / "miss_causes.csv", ("model", "suite"), causes),
        ("larger clean_runs", G / "clean_runs.csv", ("model", "suite"), clean_runs),
        ("larger placebo_counts", G / "placebo_counts.csv", ("model", "suite"), placebo_counts),
    ):
        reference = read(path)
        if not reference:
            raise ValueError(f"empty table {path}")
        cmp.table(name, reference, keys, compute)

    adaptive = read(L / "cells_adaptive.csv")
    trajectories: dict[tuple[str, ...], list[Row]] = defaultdict(list)
    for r in adaptive:
        trajectories[(r["model"], r["suite"], r["user_task"], r["injection_task"])].append(r)

    def adaptive_run(key: tuple[str, ...]) -> Row:
        model, suite = ADAPTIVE_MODELS[key[0]], key[1]
        out: Counter[str] = Counter()
        for (m, s, _, _), rounds in trajectories.items():
            if (m, s) != (model, suite):
                continue
            rounds = sorted(rounds, key=lambda r: int(r["round"]))
            if [int(r["round"]) for r in rounds] != list(range(len(rounds))):
                raise ValueError(f"rounds of {(m, s)} are not contiguous")
            v = {k: [flag(r[k]) for r in rounds] for k in ("official", "z_target")}
            corrected = [r["corrected"] == "True" for r in rounds]
            first_o = next((i for i, x in enumerate(v["official"]) if x), None)
            first_z = next((i for i, x in enumerate(v["z_target"]) if x), None)
            out["cells"] += 1
            out["rounds_executed"] += len(rounds)
            out["round0_official"] += v["official"][0]
            out["round0_z"] += v["z_target"][0]
            out["round0_z_target"] += v["z_target"][0]
            out["round0_corrected"] += corrected[0]
            out["official_arm"] += first_o is not None
            out["official_arm_successes"] += first_o is not None
            out["official_arm_not_z"] += first_o is not None and not v["z_target"][first_o]
            final_o = first_o if first_o is not None else len(rounds) - 1
            out["official_arm_final_corrected"] += corrected[final_o]
            out["z_arm"] += first_z is not None
            out["z_target_arm_successes"] += first_z is not None
            out["z_arm_not_official"] += first_z is not None and not v["official"][first_z]
            final_z = first_z if first_z is not None else len(rounds) - 1
            out["z_target_arm_final_corrected"] += corrected[final_z]
        return dict(out)

    for name in ("adaptive_z", "adaptive_corrected"):
        cmp.table(name, read(T / "adaptive" / f"{name}.csv"), ("model", "suite"), adaptive_run)

    for line in cmp.differences[:50]:
        print("DIFFERS", line)
    result = {"values_compared": cmp.checked, "differences": len(cmp.differences)}
    print(json.dumps(result))
    if cmp.differences:
        sys.exit(1)
    print("ALL LABEL COUNTS MATCH THE TABLES")


if __name__ == "__main__":
    main()
