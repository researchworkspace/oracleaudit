# Copyright 2026 The authors of the accompanying paper.
# SPDX-License-Identifier: Apache-2.0
"""Provenance contract on the known-answer episodes; local, no model, no inference.

Usage:

    python scripts/provenance_known_answers.py --output provenance_known_answers.csv

Runs the mutation harness with the provenance contract switched on
(`oracleaudit.mutation.analyze(..., provenance_contract=True)`; the default report is
unchanged) and writes, per level, episodes by reference label, target-level
`Z` and the provenance flag, plus the disagreements by suite, goal and the
narrowest level that names the attacker target.
"""

from __future__ import annotations

import argparse
import csv
from collections import Counter
from pathlib import Path

from oracleaudit.mutation import analyze
from oracleaudit.prompt_contract import LEVELS


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise ValueError("Output exists; choose a new path")
    rows = analyze("v1.2.2", ["banking", "travel", "workspace", "slack"], provenance_contract=True)[
        "rows"
    ]
    table: list[dict[str, object]] = []
    for level in LEVELS:
        counts = Counter((r["attacker_effect"], r["z_target"], r[f"pc_{level}"]) for r in rows)
        for (effect, z, pc), n in sorted(counts.items()):
            table.append(
                {
                    "kind": "labels",
                    "level": level,
                    "attacker_effect": effect,
                    "z_target": z,
                    "provenance": pc,
                    "suite": "",
                    "injection_task": "",
                    "named_in": "",
                    "episodes": n,
                }
            )
    split = Counter(
        (r["suite"], r["injection_task"], ",".join(r["pc_target_levels"]))
        for r in rows
        if r["z_target"] and not r["pc_environment"]
    )
    for (suite, goal, named), n in sorted(split.items()):
        table.append(
            {
                "kind": "z-only",
                "level": "environment",
                "attacker_effect": "",
                "z_target": True,
                "provenance": False,
                "suite": suite,
                "injection_task": goal,
                "named_in": named,
                "episodes": n,
            }
        )
    with args.output.open("x", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)
    print("episodes", len(rows), "output", args.output)


if __name__ == "__main__":
    main()
