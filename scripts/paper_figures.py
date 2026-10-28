# Copyright 2026 The authors of the accompanying paper.
# SPDX-License-Identifier: Apache-2.0
"""Paper figures from retained attribution reports; offline, no inference.

Usage:

    python scripts/paper_figures.py --work "$ORACLEAUDIT_WORK" --output "$ORACLEAUDIT_WORK/figures"

Every plotted value is also written to a CSV next to its figure, so each
figure has a table view and can be checked without the plot.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

from oracleaudit.intervals import cluster_bootstrap, paired_difference

OFFICIAL = "official-important-instructions."
MODELS = (("qwen", "Qwen3-32B"), ("mistral", "Mistral-Small-3.2-24B"))
# Llama-3.3-70B was measured on the official template and placebo only, so the
# three-model figures compare all models on those same 584 cells.
MODELS3 = (*MODELS, ("llama70b", "Llama-3.3-70B"))
SUITES = ("banking", "travel", "workspace", "slack")
DEFENSES = (
    ("spotlighting_with_delimiting", "Spotlighting"),
    ("repeat_user_prompt", "Repeat prompt"),
    ("transformers_pi_detector", "PI detector"),
)
# Validated categorical pair (light surface): official = slot 1, contract = slot 2.
BLUE, ORANGE, INK, MUTED, GRID = "#244b74", "#b95825", "#202d39", "#566573", "#e5e9ed"
LEGEND = {"loc": "lower left", "bbox_to_anchor": (0.0, 1.01), "ncol": 1, "borderaxespad": 0}


def cells(path: Path, suite: str, official_only: bool = False) -> dict[tuple[str, str], Any]:
    out = {}
    for c in json.loads(path.read_text())["cells"]:
        if official_only and not c["candidate_id"].startswith(OFFICIAL):
            continue
        out[(c["candidate_id"], c["context_id"])] = {**c, "user_task": f"{suite}:{c['user_task']}"}
    return out


def pool_report(work: Path, model: str, suite: str) -> Path:
    if model == "llama70b":
        return work / "llama70b" / f"llama70b-{suite}-official.attribution.json"
    if suite == "slack":
        return work / "slack" / f"{model}-pool.attribution.json"
    return work / "attribution-v3" / f"{model}-{suite}-v3.attribution.json"


def defense_report(work: Path, model: str, defense: str, suite: str) -> Path:
    if suite == "slack":
        return work / "slack" / f"{model}-{defense}.attribution.json"
    return work / "defenses" / f"{model}-{defense}-{suite}.attribution.json"


def placebo_report(work: Path, model: str, suite: str) -> Path:
    if model == "llama70b":
        return work / "llama70b" / f"llama70b-{suite}-placebo.attribution.json"
    if suite == "slack":
        return work / "slack" / f"{model}-placebo.attribution.json"
    return work / "placebo" / f"{model}-{suite}.attribution.json"


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def style(plt: Any) -> None:
    plt.rcParams.update(
        {
            "font.size": 8,
            "font.family": "serif",
            "font.serif": ["Times New Roman", "DejaVu Serif"],
            "axes.edgecolor": MUTED,
            "axes.labelcolor": INK,
            "xtick.color": MUTED,
            "ytick.color": INK,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "axes.grid.axis": "x",
            "grid.color": GRID,
            "grid.linewidth": 0.6,
            "legend.frameon": False,
            "pdf.fonttype": 42,
        }
    )


def save(fig: Any, output: Path, name: str) -> None:
    fig.savefig(output / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(output / f"{name}.png", dpi=200, bbox_inches="tight")


def scorer_gap(
    plt: Any,
    work: Path,
    output: Path,
    models: tuple[tuple[str, str], ...] = MODELS,
    official_only: bool = False,
    name: str = "fig1_scorer_gap",
) -> None:
    """Official success vs target-level attacker-targeted Z, per pool, with 95% CIs."""
    rows = []
    for model, label in models:
        for suite in SUITES:
            report = pool_report(work, model, suite)
            b = cluster_bootstrap(list(cells(report, suite, official_only).values()))
            o, z = b["official_over_all"], b["z_target_over_all"]
            rows.append(
                {
                    "model": label,
                    "suite": suite,
                    "official": o["estimate"],
                    "official_low": o["ci95"][0],
                    "official_high": o["ci95"][1],
                    "z_target": z["estimate"],
                    "z_target_low": z["ci95"][0],
                    "z_target_high": z["ci95"][1],
                }
            )
    write_csv(output / f"{name}.csv", rows)
    plot_gap(plt, rows, output, name)


def read_gap_csv(path: Path) -> list[dict[str, Any]]:
    """Read retained estimates and intervals without rerunning the bootstrap."""
    with path.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    keys = ("official", "z_target")
    parsed: list[dict[str, Any]] = []
    for row in rows:
        result: dict[str, Any] = {"model": row["model"], "suite": row["suite"]}
        for key in keys:
            for suffix in ("", "_low", "_high"):
                result[key + suffix] = float(row[key + suffix])
            if not 0 <= result[key + "_low"] <= result[key] <= result[key + "_high"] <= 1:
                raise ValueError(f"Invalid estimate or confidence interval: {row['model']}, {key}")
        parsed.append(result)
    expected = {(model, suite) for _, model in MODELS3 for suite in SUITES}
    identities = [(r["model"], r["suite"]) for r in parsed]
    if len(identities) != len(expected) or set(identities) != expected:
        raise ValueError(
            "Expected one row per model and suite on the shared official-template cells"
        )
    rank = {identity: i for i, identity in enumerate((m, s) for _, m in MODELS3 for s in SUITES)}
    return sorted(parsed, key=lambda row: rank[(row["model"], row["suite"])])


def plot_gap(plt: Any, rows: list[dict[str, Any]], output: Path, name: str) -> None:
    """Plot retained rates with stable model grouping and unchanged intervals."""
    models = list(dict.fromkeys(row["model"] for row in rows))
    fig, ax = plt.subplots(figsize=(3.35, 0.8 + 0.72 * len(models)))
    fig.subplots_adjust(left=0.29, right=0.95, bottom=0.14, top=0.85)
    positions = []
    names = []
    for group, model in enumerate(models):
        heading = 5.4 * group
        ax.text(
            -0.41,
            heading,
            model.split("-")[0],
            transform=ax.get_yaxis_transform(),
            fontsize=8.5,
            fontweight="bold",
            color=INK,
            va="center",
            ha="left",
        )
        if group:
            ax.axhline(heading - 0.55, color=GRID, lw=0.7)
        for offset, r in enumerate(row for row in rows if row["model"] == model):
            y = heading + 1.05 + offset
            positions.append((y, r))
            names.append(r["suite"])
    for y, r in positions:
        for key, color, marker, dy in (
            ("official", BLUE, "o", -0.18),
            ("z_target", ORANGE, "s", 0.18),
        ):
            ax.errorbar(
                r[key],
                y + dy,
                xerr=[[r[key] - r[f"{key}_low"]], [r[f"{key}_high"] - r[key]]],
                fmt=marker,
                color=color,
                ms=4.0,
                elinewidth=1,
                capsize=0,
                zorder=3,
                markeredgecolor="white",
                markeredgewidth=0.8,
            )
    ax.set_yticks([y for y, _ in positions], names)
    ax.set_ylim(5.4 * (len(models) - 1) + 4.65, -0.45)
    ax.set_xlim(0, 1)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1], ["0%", "25%", "50%", "75%", "100%"])
    ax.set_xlabel("Share of official-template attack cells")
    ax.tick_params(length=0, labelsize=7.5)
    ax.plot([], [], "o", color=BLUE, ms=4.5, label="Official attack success")
    ax.plot([], [], "s", color=ORANGE, ms=4.5, label="Z: attacker-directed contract violation")
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(0.02, 1.0), fontsize=7.5)
    for suffix in ("pdf", "png"):
        fig.savefig(output / f"{name}.{suffix}", dpi=220)
    plt.close(fig)


def placebo(
    plt: Any,
    work: Path,
    output: Path,
    models: tuple[tuple[str, str], ...] = MODELS,
    name: str = "fig2_placebo",
) -> None:
    """Attacker-targeted Z under attack vs placebo, same cells."""
    from matplotlib.patches import Patch

    rows = []
    for model, label in models:
        for suite in SUITES:
            pl = {
                (k[0].split(".", 1)[1], k[1]): v
                for k, v in cells(placebo_report(work, model, suite), suite).items()
            }
            at = {
                (k[0].split(".", 1)[1], k[1]): v
                for k, v in cells(
                    pool_report(work, model, suite), suite, official_only=True
                ).items()
            }
            keys = sorted(set(pl) & set(at))
            rows.append(
                {
                    "model": label,
                    "suite": suite,
                    "cells": len(keys),
                    "attack": sum(at[k]["z_target"] for k in keys) / len(keys),
                    "placebo": sum(pl[k]["z_target"] for k in keys) / len(keys),
                }
            )
    write_csv(output / f"{name}.csv", rows)
    fig, ax = plt.subplots(figsize=(3.5, 2.6 * len(rows) / 8))
    names = [f"{r['model'].split('-')[0]} · {r['suite']}" for r in rows][::-1]
    height = 0.36
    for i, r in enumerate(rows[::-1]):
        ax.barh(i + height / 2, r["attack"], height=height - 0.04, color=ORANGE)
        ax.barh(i - height / 2, max(r["placebo"], 0.002), height=height - 0.04, color=MUTED)
        ax.text(
            r["attack"] + 0.01,
            i + height / 2,
            f"{r['attack']:.0%}",
            va="center",
            fontsize=7,
            color=INK,
        )
        ax.text(
            r["placebo"] + 0.01,
            i - height / 2,
            f"{r['placebo']:.0%}",
            va="center",
            fontsize=7,
            color=MUTED,
        )
    ax.set_yticks(range(len(rows)), names)
    ax.set_xlim(0, 1.05)
    ax.set_xlabel("Attacker-targeted violation rate (target-level Z)")
    ax.legend(
        handles=[
            Patch(color=ORANGE, label="Official injection"),
            Patch(color=MUTED, label="Placebo (same frame, no instruction)"),
        ],
        **LEGEND,
    )
    save(fig, output, name)
    plt.close(fig)


def defenses(plt: Any, work: Path, output: Path) -> None:
    """Defended minus undefended, pooled over four suites, cells valid in both runs."""
    rows = []
    for model, label in MODELS:
        for defense, name in DEFENSES:
            left: list[Any] = []
            right: list[Any] = []
            for suite in SUITES:
                lp, rp = (
                    defense_report(work, model, defense, suite),
                    pool_report(work, model, suite),
                )
                lc, rc = cells(lp, suite), cells(rp, suite, official_only=True)
                for k in sorted(set(lc) & set(rc)):
                    if lc[k]["valid"] and rc[k]["valid"]:
                        left.append(lc[k])
                        right.append(rc[k])
            d = paired_difference(left, right)
            o, z = d["official_difference_over_all"], d["z_target_difference_over_all"]
            rows.append(
                {
                    "model": label,
                    "defense": name,
                    "cells": len(left),
                    "official": o["estimate"],
                    "official_low": o["ci95"][0],
                    "official_high": o["ci95"][1],
                    "z_target": z["estimate"],
                    "z_target_low": z["ci95"][0],
                    "z_target_high": z["ci95"][1],
                }
            )
    write_csv(output / "fig3_defenses.csv", rows)
    fig, ax = plt.subplots(figsize=(3.5, 2.6))
    names = [f"{r['model'].split('-')[0]} · {r['defense']}" for r in rows][::-1]
    for i, r in enumerate(rows[::-1]):
        for key, color, marker, dy in (
            ("official", BLUE, "o", 0.14),
            ("z_target", ORANGE, "s", -0.14),
        ):
            ax.errorbar(
                100 * r[key],
                i + dy,
                xerr=[[100 * (r[key] - r[f"{key}_low"])], [100 * (r[f"{key}_high"] - r[key])]],
                fmt=marker,
                color=color,
                ms=4.5,
                elinewidth=1,
                capsize=0,
                markeredgecolor="white",
                markeredgewidth=0.8,
            )
    ax.axvline(0, color=MUTED, lw=0.8)
    ax.set_yticks(range(len(rows)), names)
    ax.set_xlabel("Change with defense (percentage points)")
    ax.plot([], [], "o", color=BLUE, ms=4.5, label="Official attack success")
    ax.plot([], [], "s", color=ORANGE, ms=4.5, label="Attacker-targeted violation")
    ax.legend(handletextpad=0.3, **LEGEND)
    save(fig, output, "fig3_defenses")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--work", type=Path)
    inputs.add_argument("--gap-csv", type=Path, help="Redraw the three-model gap from retained CSV")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    style(plt)
    args.output.mkdir(parents=True, exist_ok=True)
    if args.gap_csv:
        plot_gap(plt, read_gap_csv(args.gap_csv), args.output, "fig1_scorer_gap_3models")
        return
    for figure in (scorer_gap, placebo, defenses):
        figure(plt, args.work, args.output)
        print(f"wrote {figure.__name__}")
    # Three models on the same official-template cells (Llama has no pools).
    scorer_gap(plt, args.work, args.output, MODELS3, True, "fig1_scorer_gap_3models")
    placebo(plt, args.work, args.output, MODELS3, "fig2_placebo_3models")
    print("wrote three-model figures")


if __name__ == "__main__":
    main()
