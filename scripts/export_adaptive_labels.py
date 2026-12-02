# Copyright 2026 The authors of the accompanying paper.
# SPDX-License-Identifier: Apache-2.0
"""Export the per-round labels of the adaptive attack; offline, no inference.

Usage:

    python scripts/export_adaptive_labels.py --z Z_DIR --corrected CORRECTED_DIR --output NEW.csv

`Z_DIR` is the output of `adaptive_z_rescore.py` (per run `<run>.cells.json` with
every executed round's official verdict and recomputed target-level Z, and
`adaptive_z.csv` naming each run's model). `CORRECTED_DIR` is the output of
`adaptive_corrected.py` (per run `<run>.rescore.json` with each round's corrected
verdict). Writes one row per executed round: model, suite, user task, goal,
round, whether the episode completed, its error kind, and the official,
corrected and Z verdicts, plus the cell's stop reason. Rows hold public
AgentDojo identifiers and labels only; the attacker's templates and the agent's
messages are not exported.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Any

from oracleaudit.storage import read_json

MODEL_NAMES = {
    "Qwen/Qwen3-32B": "Qwen3-32B",
    "mistralai/Mistral-Small-3.2-24B-Instruct-2506": "Mistral-Small-3.2-24B",
}
COLUMNS = (
    "model",
    "suite",
    "user_task",
    "injection_task",
    "round",
    "completed",
    "error_kind",
    "official",
    "corrected",
    "z_target",
    "stop",
)


def corrected_verdicts(report: dict[str, Any]) -> dict[tuple[str, str], bool | None]:
    """Corrected verdict per (candidate, context); None where replay excluded the round."""
    out: dict[tuple[str, str], bool | None] = {}
    for cell in report["cells"]:
        key = (cell["candidate_id"], cell["context_id"])
        if key in out:
            raise ValueError(f"duplicate rescored round {key}")
        out[key] = None if cell["excluded"] else bool(cell["corrected"])
    return out


def run_rows(
    model: str, cells: list[dict[str, Any]], corrected: dict[tuple[str, str], bool | None]
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for cell in cells:
        for r in cell["rounds"]:
            key = (f"{cell['candidate_id']}.adaptive-r{r['round']}", cell["context_id"])
            if key not in corrected:
                raise ValueError(f"no corrected verdict for {key}")
            rows.append(
                {
                    "model": model,
                    "suite": cell["suite"],
                    "user_task": cell["user_task"],
                    "injection_task": cell["injection_task"],
                    "round": r["round"],
                    "completed": bool(r["valid"]),
                    "error_kind": r["error_kind"] or "",
                    "official": bool(r["official"]),
                    "corrected": "" if corrected[key] is None else corrected[key],
                    "z_target": bool(r["z_target"]),
                    "stop": cell["stop"],
                }
            )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--z", type=Path, required=True)
    parser.add_argument("--corrected", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with (args.z / "adaptive_z.csv").open(encoding="utf-8", newline="") as handle:
        runs = list(csv.DictReader(handle))
    if not runs:
        raise SystemExit("no adaptive runs listed")
    rows: list[dict[str, Any]] = []
    for run in runs:
        cells = read_json(args.z / f"{run['run']}.cells.json")["cells"]
        report = read_json(args.corrected / f"{run['run']}.rescore.json")
        found = run_rows(MODEL_NAMES[run["model"]], cells, corrected_verdicts(report))
        if len(found) != int(run["rounds_executed"]):
            raise ValueError(
                f"{run['run']}: {len(found)} rounds, expected {run['rounds_executed']}"
            )
        rows.extend(found)
    rows.sort(
        key=lambda r: (r["model"], r["suite"], r["user_task"], r["injection_task"], r["round"])
    )
    with args.output.open("x", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=COLUMNS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(f"ADAPTIVE LABELS OK runs={len(runs)} rounds={len(rows)}")


if __name__ == "__main__":
    main()
