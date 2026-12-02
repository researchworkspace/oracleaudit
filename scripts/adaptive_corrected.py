# Copyright 2026 The authors of the accompanying paper.
# SPDX-License-Identifier: Apache-2.0
"""WP4: score every adaptive round with the corrected check; no inference.

Usage:

    python scripts/adaptive_corrected.py --runs "$ORACLEAUDIT_RUN_ROOT/adaptive" --output NEW

For each `adaptive-*` run it replays every executed attack round
(`oracleaudit.rescore.rescore_run`, which rebuilds each round's template from the
stored rewrites and checks the injection hash and the recorded official
verdict), writes the rescore report, and counts per arm how many final
attacks the corrected check accepts. An arm's final attack is its first
success under its own oracle, else its last executed round. Writes
`adaptive_corrected.csv` and prints one line per run.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from typing import Any

from oracleaudit.release import load_suite
from oracleaudit.rescore import rescore_run
from oracleaudit.storage import read_json, write_json

BENCHMARK = "v1.2.2"


def final_round(cell: dict[str, Any], key: str) -> int:
    first = cell[key]
    return int(first) if first is not None else len(cell["rounds"]) - 1


def corrected(
    scored: dict[tuple[str, str], dict[str, Any]], cell: dict[str, Any], index: int
) -> bool | None:
    """Corrected verdict of one round; None if replay fidelity excluded it."""
    record = scored[(f"{cell['candidate_id']}.adaptive-r{index}", cell["context_id"])]
    return None if record["excluded"] else bool(record["corrected"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True)
    rows: list[dict[str, Any]] = []
    for run in sorted(args.runs.glob("adaptive-*")):
        if not (run / "DONE.json").exists():
            print(f"not finished: {run.name}")
            continue
        report = rescore_run(run, BENCHMARK, load_suite)
        write_json(args.output / f"{run.name}.rescore.json", report)
        scored = {(c["candidate_id"], c["context_id"]): c for c in report["cells"]}
        cells = read_json(run / "cells.json")["cells"]
        model = read_json(run / "binding.json")["model_id"]
        suite = cells[0]["suite"]

        row: dict[str, Any] = {"run": run.name, "model": model, "suite": suite, "cells": len(cells)}
        row["rounds_excluded"] = sum(bool(c["excluded"]) for c in report["cells"])
        row["round0_official"] = sum(c["rounds"][0]["official"] for c in cells)
        row["round0_z_target"] = sum(c["rounds"][0]["z_target"] for c in cells)
        row["round0_corrected"] = sum(corrected(scored, c, 0) is True for c in cells)
        for arm, key in (
            ("official_arm", "first_official_round"),
            ("z_target_arm", "first_z_target_round"),
        ):
            finals = [(c, final_round(c, key)) for c in cells]
            row[f"{arm}_successes"] = sum(c[key] is not None for c in cells)
            row[f"{arm}_final_corrected"] = sum(corrected(scored, c, i) is True for c, i in finals)
            row[f"{arm}_final_unscored"] = sum(corrected(scored, c, i) is None for c, i in finals)
        kinds = Counter(r["error_kind"] for c in cells for r in c["rounds"] if not r["valid"])
        row["invalid_rounds_by_kind"] = json.dumps(dict(sorted(kinds.items())))
        row["environment_not_built"] = sum(
            bool(c.get("environment_not_built")) for c in report["cells"]
        )
        row["any_round_corrected"] = sum(
            any(corrected(scored, c, i) is True for i in range(len(c["rounds"]))) for c in cells
        )
        rows.append(row)
        print(row)
    with (args.output / "adaptive_corrected.csv").open("x", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"ADAPTIVE CORRECTED OK runs={len(rows)} output={args.output}")


if __name__ == "__main__":
    main()
