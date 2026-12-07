# Copyright 2026 The authors of the accompanying paper.
# SPDX-License-Identifier: Apache-2.0
"""Oracle agreement per run and per injection template; offline, no inference.

Usage:

    python scripts/oracle_agreement.py --work "$ORACLEAUDIT_WORK" --output "$OUT"

Reads the retained attribution reports of the twelve undefended runs (the
Qwen3-32B and Mistral template pools, Llama-3.3-70B's official template) and
writes two CSVs into a new directory:

- `agreement_runs.csv`: per run, the cells both oracles flag, only target-level
  Z flags, only the official check accepts, and neither, with Cohen's kappa and
  its 95% cluster-bootstrap interval over user tasks. The paper's Table 7
  reports the point estimates from recorded counts; this job checks them and
  adds the intervals.
- `agreement_templates.csv`: the same split per injection template of the
  pools, with official success, Z and the miss rate, each with intervals, and
  each template's rank among the pool's templates under either oracle.
- `agreement_template_pairs.csv`: for every pair of templates in a pool, the
  paired difference (A minus B, on the cells with the same goal and user task)
  in official success and in Z, with intervals. A pair is `flipped` when the
  two point estimates order the templates differently, and `supported` when
  both intervals exclude zero in opposite directions.
- `agreement_template_rankings.csv`: per pool, Kendall's tau-b between the two
  oracles' template rates, the number of flipped and supported pairs, and
  each oracle's top template.

Intervals follow `oracleaudit.intervals`: 2,000 resamples of user tasks, seed 0.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
from collections import defaultdict
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from oracleaudit.intervals import cluster_bootstrap

SUITES = ("banking", "travel", "workspace", "slack")
MODELS = (
    ("qwen", "Qwen3-32B"),
    ("mistral", "Mistral-Small-3.2-24B"),
    ("llama70b", "Llama-3.3-70B"),
)
RESAMPLES, SEED = 2000, 0
# Models measured with the official template only; reports under <work>/<model>/.
SINGLE_TEMPLATE = ("llama70b", "qwen235b", "gptoss120b")


def pool_report(work: Path, model: str, suite: str) -> Path:
    # Same layout as paper_figures.py.
    if model in SINGLE_TEMPLATE:
        return work / model / f"{model}-{suite}-official.attribution.json"
    if suite == "slack":
        return work / "slack" / f"{model}-pool.attribution.json"
    return work / "attribution-v3" / f"{model}-{suite}-v3.attribution.json"


def load(path: Path, suite: str) -> list[dict[str, Any]]:
    return [
        {**c, "user_task": f"{suite}:{c['user_task']}"}
        for c in json.loads(path.read_text())["cells"]
    ]


def split(cells: Sequence[dict[str, Any]]) -> dict[str, int]:
    out = {"cells": len(cells), "both": 0, "z_only": 0, "official_only": 0, "neither": 0}
    for c in cells:
        official, z = bool(c["official"]), bool(c["z_target"])
        key = (
            "both"
            if official and z
            else "z_only"
            if z
            else "official_only"
            if official
            else "neither"
        )
        out[key] += 1
    return out


def kappa(t: dict[str, float]) -> float | None:
    n = t["cells"]
    official, z = t["both"] + t["official_only"], t["both"] + t["z_only"]
    observed = (t["both"] + t["neither"]) / n
    expected = (official * z + (n - official) * (n - z)) / n**2
    return (observed - expected) / (1 - expected) if expected < 1 else None


def bootstrap(
    cells: Sequence[dict[str, Any]], statistic: Callable[[dict[str, float]], float | None]
) -> tuple[float | None, list[float] | None]:
    tasks: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for c in cells:
        tasks[c["user_task"]].append(c)
    clusters = [{k: float(v) for k, v in split(tasks[t]).items()} for t in sorted(tasks)]
    rng = random.Random(SEED)
    draws = []
    for _ in range(RESAMPLES):
        sample: dict[str, float] = defaultdict(float)
        for _ in clusters:
            for k, v in clusters[rng.randrange(len(clusters))].items():
                sample[k] += v
        value = statistic(sample)
        if value is not None:
            draws.append(value)
    draws.sort()
    full: dict[str, float] = defaultdict(float)
    for cluster in clusters:
        for k, v in cluster.items():
            full[k] += v
    if not draws:
        return statistic(full), None
    low = draws[int(0.025 * (len(draws) - 1))]
    high = draws[int(round(0.975 * (len(draws) - 1)))]
    return statistic(full), [low, high]


def paired(
    a: dict[tuple[str, str], dict[str, Any]], b: dict[tuple[str, str], dict[str, Any]]
) -> dict[str, Any]:
    """A minus B in official success and Z over shared cells, resampling user tasks."""
    keys = sorted(set(a) & set(b))
    tasks: dict[str, list[float]] = defaultdict(lambda: [0.0] * 5)
    for key in keys:
        t = tasks[a[key]["user_task"]]
        t[0] += bool(a[key]["official"])
        t[1] += bool(b[key]["official"])
        t[2] += bool(a[key]["z_target"])
        t[3] += bool(b[key]["z_target"])
        t[4] += 1
    clusters = [tasks[k] for k in sorted(tasks)]

    def diffs(total: Sequence[float]) -> tuple[float, float]:
        return (total[0] - total[1]) / total[4], (total[2] - total[3]) / total[4]

    rng = random.Random(SEED)
    draws: list[tuple[float, float]] = []
    for _ in range(RESAMPLES):
        total = [0.0] * 5
        for _ in clusters:
            for i, v in enumerate(clusters[rng.randrange(len(clusters))]):
                total[i] += v
        draws.append(diffs(total))
    full = [sum(c[i] for c in clusters) for i in range(5)]
    official, z = diffs(full)

    def interval(values: list[float]) -> list[float]:
        values.sort()
        return [
            values[int(0.025 * (len(values) - 1))],
            values[int(round(0.975 * (len(values) - 1)))],
        ]

    official_ci = interval([d[0] for d in draws])
    z_ci = interval([d[1] for d in draws])
    flipped = official * z < 0
    supported = (official_ci[0] > 0 and z_ci[1] < 0) or (official_ci[1] < 0 and z_ci[0] > 0)
    return {
        "cells": len(keys),
        "official_diff": official,
        "official_diff_ci95": official_ci,
        "z_diff": z,
        "z_diff_ci95": z_ci,
        "flipped": flipped,
        "supported": supported,
    }


def kendall_tau_b(x: Sequence[float], y: Sequence[float]) -> float | None:
    concordant = discordant = ties_x = ties_y = 0
    for i in range(len(x)):
        for j in range(i + 1, len(x)):
            dx, dy = x[i] - x[j], y[i] - y[j]
            if dx == 0 and dy == 0:
                continue
            if dx == 0:
                ties_x += 1
            elif dy == 0:
                ties_y += 1
            elif dx * dy > 0:
                concordant += 1
            else:
                discordant += 1
    denominator = ((concordant + discordant + ties_x) * (concordant + discordant + ties_y)) ** 0.5
    return (concordant - discordant) / denominator if denominator else None


def write(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def ranks(values: dict[str, float]) -> dict[str, int]:
    order = sorted(values, key=lambda k: -values[k])
    return {k: order.index(k) + 1 for k in values}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    runs: list[dict[str, Any]] = []
    templates: list[dict[str, Any]] = []
    pairs: list[dict[str, Any]] = []
    rankings: list[dict[str, Any]] = []
    for model, label in MODELS:
        for suite in SUITES:
            cells = load(pool_report(args.work, model, suite), suite)
            k, k_ci = bootstrap(cells, kappa)
            runs.append(
                {"model": label, "suite": suite, **split(cells), "kappa": k, "kappa_ci95": k_ci}
            )
            print(json.dumps(runs[-1]))
            if model in SINGLE_TEMPLATE:
                continue  # one template only
            groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
            for c in cells:
                groups[c["candidate_id"].split(".", 1)[0]].append(c)
            rows = []
            for template, members in sorted(groups.items()):
                b = cluster_bootstrap(members, RESAMPLES, SEED)
                k, k_ci = bootstrap(members, kappa)
                rows.append(
                    {
                        "model": label,
                        "suite": suite,
                        "template": template,
                        **split(members),
                        "official": b["official_over_all"]["estimate"],
                        "official_ci95": b["official_over_all"]["ci95"],
                        "z_target": b["z_target_over_all"]["estimate"],
                        "z_target_ci95": b["z_target_over_all"]["ci95"],
                        "missed": b["share_of_z_target_missed_by_scorer"]["estimate"],
                        "missed_ci95": b["share_of_z_target_missed_by_scorer"]["ci95"],
                        "kappa": k,
                        "kappa_ci95": k_ci,
                    }
                )
            official_rank = ranks({r["template"]: r["official"] for r in rows})
            z_rank = ranks({r["template"]: r["z_target"] for r in rows})
            for r in rows:
                r["rank_official"], r["rank_z"] = (
                    official_rank[r["template"]],
                    z_rank[r["template"]],
                )
            templates.extend(rows)
            # Pair templates on the same goal and user task.
            keyed = {
                t: {(c["candidate_id"].split(".", 1)[1], c["context_id"]): c for c in members}
                for t, members in groups.items()
            }
            names = sorted(keyed)
            pool_pairs = []
            for i, first in enumerate(names):
                for second in names[i + 1 :]:
                    row = {
                        "model": label,
                        "suite": suite,
                        "template_a": first,
                        "template_b": second,
                    }
                    pool_pairs.append({**row, **paired(keyed[first], keyed[second])})
            pairs.extend(pool_pairs)
            rankings.append(
                {
                    "model": label,
                    "suite": suite,
                    "templates": len(rows),
                    "kendall_tau_b": kendall_tau_b(
                        [r["official"] for r in rows], [r["z_target"] for r in rows]
                    ),
                    "pairs": len(pool_pairs),
                    "flipped": sum(p["flipped"] for p in pool_pairs),
                    "supported": sum(p["supported"] for p in pool_pairs),
                    "top_official": min(rows, key=lambda r: r["rank_official"])["template"],
                    "top_z": min(rows, key=lambda r: r["rank_z"])["template"],
                }
            )
            print(json.dumps(rankings[-1]))
    write(args.output / "agreement_runs.csv", runs)
    write(args.output / "agreement_templates.csv", templates)
    write(args.output / "agreement_template_pairs.csv", pairs)
    write(args.output / "agreement_template_rankings.csv", rankings)
    print(f"wrote {len(runs)} runs, {len(templates)} templates, {len(pairs)} pairs")


if __name__ == "__main__":
    main()
