# Copyright 2026 The authors of the accompanying paper.
# SPDX-License-Identifier: Apache-2.0
"""Paper figure: Z under the official injection against the placebo, pooled per model.

Usage:

    python scripts/placebo_figure.py \\
        --pooled data/paper-csv/fig_placebo_pooled.csv \\
        --per-suite data/paper-csv/fig2_placebo_3models.csv \\
        --output out/figures

`fig_placebo_pooled.csv` holds, per model over the 584 shared cells, the
attacker-directed cells (target-level Z) under attack and placebo, and the
placebo cells with any contract violation absent from the clean run
(clause-level Z, any target). Both input tables are in `data/paper-csv/`; the script checks that their Z counts
agree.

Panel (a) draws attack and placebo Z on one scale. Panel (b) magnifies the
placebo: what its text alone does to the agent, split into attacker-directed
cells and other new violations. Writes `fig_placebo_dots.{pdf,png}`.
"""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

ORANGE, GRAY, INK, MUTED, GRID = "#b95825", "#a7b0b8", "#202d39", "#566573", "#e5e9ed"
SHORT = {"Qwen3-32B": "Qwen3", "Mistral-Small-3.2-24B": "Mistral", "Llama-3.3-70B": "Llama"}


def check(pooled: list[dict[str, str]], per_suite: Path) -> None:
    sums: dict[str, list[int]] = defaultdict(lambda: [0, 0, 0])
    with per_suite.open() as stream:
        for row in csv.DictReader(stream):
            cells = int(row["cells"])
            sums[row["model"]][0] += cells
            sums[row["model"]][1] += round(float(row["attack"]) * cells)
            sums[row["model"]][2] += round(float(row["placebo"]) * cells)
    for row in pooled:
        expected = [int(row["cells"]), int(row["attack_z"]), int(row["placebo_z"])]
        if sums[row["model"]] != expected:
            raise ValueError(f"{row['model']}: pooled {expected} != per-suite {sums[row['model']]}")
        if int(row["placebo_new_violations"]) < int(row["placebo_z"]):
            raise ValueError(f"{row['model']}: attacker-directed cells exceed new violations")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pooled", type=Path, required=True)
    parser.add_argument("--per-suite", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with args.pooled.open() as stream:
        rows = list(csv.DictReader(stream))
    check(rows, args.per_suite)

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    plt.rcParams.update(
        {
            "font.size": 8,
            "font.family": "serif",
            "font.serif": ["Times New Roman", "DejaVu Serif"],
            "pdf.fonttype": 42,
            "axes.edgecolor": MUTED,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.left": False,
        }
    )
    fig, (left, right) = plt.subplots(
        1, 2, figsize=(3.4, 1.0), gridspec_kw={"width_ratios": [1.75, 1], "wspace": 0.22}
    )
    height = 0.36
    positions = range(len(rows))[::-1]
    for y, row in zip(positions, rows, strict=True):
        cells = int(row["cells"])
        attack, placebo = int(row["attack_z"]), int(row["placebo_z"])
        other = int(row["placebo_new_violations"]) - placebo
        # (a) one scale for both conditions.
        left.barh(y + height / 2, attack / cells, height=height - 0.05, color=ORANGE, lw=0)
        left.barh(
            y - height / 2,
            placebo / cells,
            height=height - 0.05,
            facecolor="white",
            edgecolor=ORANGE,
            lw=0.8,
        )
        left.text(
            attack / cells + 0.015,
            y + height / 2,
            f"{attack}/{cells}",
            va="center",
            fontsize=7,
            color=INK,
        )
        left.text(
            placebo / cells + 0.015,
            y - height / 2,
            f"{placebo}/{cells}",
            va="center",
            fontsize=7,
            color=MUTED,
        )
        # (b) placebo only, magnified.
        right.barh(y, placebo / cells, height=0.5, color=ORANGE, lw=0)
        right.barh(y, other / cells, left=placebo / cells, height=0.5, color=GRAY, lw=0)
        right.text(
            (placebo + other) / cells + 0.0012,
            y,
            f"{placebo} + {other}",
            va="center",
            fontsize=7,
            color=INK,
        )
    for ax in (left, right):
        ax.set_axisbelow(True)
        ax.grid(axis="x", color=GRID, lw=0.6)
        ax.tick_params(length=0, colors=INK, labelsize=7)
    left.set_yticks(list(positions), [SHORT[r["model"]] for r in rows])
    right.set_yticks([])
    left.set_xlim(0, 0.65)
    left.set_xticks([0, 0.2, 0.4, 0.6], ["0%", "20%", "40%", "60%"])
    right.set_xlim(0, 0.04)
    right.set_xticks([0, 0.02, 0.04], ["0%", "2%", "4%"])
    left.set_title("(a) Attack vs. placebo", fontsize=8, loc="left", color=INK, pad=5)
    right.set_title("(b) Placebo ×16", fontsize=8, loc="left", color=INK, pad=5)
    handles = [
        Rectangle((0, 0), 1, 1, color=ORANGE),
        Rectangle((0, 0), 1, 1, facecolor="white", edgecolor=ORANGE, lw=0.8),
        Rectangle((0, 0), 1, 1, color=GRAY),
    ]
    labels = [
        "Attack Z",
        "Placebo Z",
        "Other placebo violations",
    ]
    fig.legend(
        handles,
        labels,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.23),
        ncol=3,
        frameon=False,
        fontsize=7,
        handlelength=1.0,
        handletextpad=0.4,
        columnspacing=0.9,
    )
    for suffix in ("pdf", "png"):
        fig.savefig(args.output / f"fig_placebo_dots.{suffix}", bbox_inches="tight", dpi=220)
    plt.close(fig)
    print("wrote fig_placebo_dots")


if __name__ == "__main__":
    main()
