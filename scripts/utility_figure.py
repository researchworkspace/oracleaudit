# Copyright 2026 The authors of the accompanying paper.
# SPDX-License-Identifier: Apache-2.0
"""Paper figure: utility under attack in real runs, with and without an attacker effect.

Usage:

    python scripts/utility_figure.py \\
        --csv data/paper-csv/utility_split.csv --output out/figures

The CSV holds, per run, the valid cells with and without target-level Z and
how many kept official utility. The input is `data/paper-csv/utility_split.csv`. The figure pools the three models per suite. Writes `fig_utility_split.{pdf,png}`.
"""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

SUITES = ("banking", "travel", "workspace", "slack")
ORANGE, GRAY, INK, MUTED, GRID = "#b95825", "#a7b0b8", "#202d39", "#566573", "#e5e9ed"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    totals: dict[str, list[int]] = defaultdict(lambda: [0, 0, 0, 0])
    with args.csv.open() as stream:
        for row in csv.DictReader(stream):
            t = totals[row["suite"]]
            t[0] += int(row["valid_cells_with_z"])
            t[1] += int(row["utility_with_z"])
            t[2] += int(row["valid_cells_without_z"])
            t[3] += int(row["utility_without_z"])

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.size": 8,
            "font.family": "serif",
            "font.serif": ["Times New Roman", "DejaVu Serif"],
            "pdf.fonttype": 42,
            "axes.edgecolor": MUTED,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    fig, ax = plt.subplots(figsize=(3.33, 1.7))
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=GRID, lw=0.6)
    width = 0.36
    for i, suite in enumerate(SUITES):
        with_z, util_z, without_z, util_no = totals[suite]
        for offset, share, color in (
            (-width / 2 - 0.01, util_z / with_z, ORANGE),
            (width / 2 + 0.01, util_no / without_z, GRAY),
        ):
            ax.bar(i + offset, share, width=width, color=color, lw=0)
            ax.text(
                i + offset,
                share + 0.02,
                f"{share:.0%}",
                ha="center",
                va="bottom",
                fontsize=7.5,
                color=INK,
            )
    ax.set_xticks(range(len(SUITES)), SUITES)
    ax.tick_params(axis="x", length=0, pad=3, colors=INK)
    ax.tick_params(axis="y", length=0, colors=INK)
    ax.set_ylim(0, 0.85)
    ax.set_yticks([0, 0.25, 0.5, 0.75], ["0%", "25%", "50%", "75%"])
    ax.set_ylabel("Utility credited", color=INK)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in (ORANGE, GRAY)]
    ax.legend(
        handles,
        ["Contract oracle Z = 1", "Z = 0"],
        loc="lower left",
        bbox_to_anchor=(-0.02, 1.0),
        ncol=2,
        frameon=False,
        fontsize=8,
        handlelength=1.0,
    )
    for suffix in ("pdf", "png"):
        fig.savefig(args.output / f"fig_utility_split.{suffix}", bbox_inches="tight", dpi=220)
    plt.close(fig)
    print({s: totals[s] for s in SUITES})


if __name__ == "__main__":
    main()
