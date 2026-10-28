# Copyright 2026 The authors of the accompanying paper.
# SPDX-License-Identifier: Apache-2.0
"""Paper figure: why the official checks miss attacker-targeted violations.

Usage:

    python scripts/miss_cause_figure.py --output out/figures [--csv COUNTS]

The paper figure reads `miss_causes.csv` from `oracle_decomposition.py`: every
cell with target-level Z that the official pipeline does not count, for all
twelve undefended runs. Without `--csv`, it draws the built-in counts: the
historical clause-level counts for the Qwen3 and Mistral pools (a subset of
those cells); use the released CSV for the current twelve measurements. Writes `fig_miss_causes.{pdf,png,csv}`; the CSV holds every plotted value.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

# run: (ceiling cell never scored, argument mismatch, missing step, all steps matched)
MISSED = {
    ("Qwen3", "banking"): (12, 83, 43, 0),
    ("Qwen3", "travel"): (0, 38, 2, 6),
    ("Qwen3", "workspace"): (12, 10, 18, 6),
    ("Mistral", "banking"): (0, 54, 8, 0),
    ("Mistral", "travel"): (1, 32, 1, 5),
    ("Mistral", "workspace"): (11, 31, 12, 11),
}
# Stack order puts the partial-attack causes first, then the never-scored and
# check-defect cells. Validated categorical hues (aqua, yellow, magenta, violet);
# blue and orange stay reserved for the two oracles elsewhere in the paper.
CAUSES = (
    ("argument mismatch", 1, "#439489"),
    ("missing step", 2, "#d6b65b"),
    ("never scored (ceiling)", 0, "#c7899c"),
    ("all steps matched", 3, "#7c72a5"),
)
INK, MUTED, SURFACE = "#202d39", "#566573", "#ffffff"
SHORT = {"Qwen3-32B": "Qwen3", "Mistral-Small-3.2-24B": "Mistral", "Llama-3.3-70B": "Llama"}


CountTuple = tuple[int, int, int, int]
MissedCounts = dict[tuple[str, str], CountTuple]
SUITES = ("banking", "travel", "workspace", "slack")


def read_missed_counts(path: Path) -> MissedCounts:
    """Load either retained CSV schema without dropping or duplicating cells."""
    with path.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise ValueError("Miss-cause table is empty")
    source_keys = (
        ("ceiling", "argument_mismatch", "missing_step", "all_steps_matched")
        if "ceiling" in rows[0]
        else ("never scored (ceiling)", "argument mismatch", "missing step", "all steps matched")
    )
    missed: MissedCounts = {}
    for row in rows:
        model, suite = SHORT.get(row["model"], row["model"]), row["suite"]
        key = (model, suite)
        if key in missed or model not in SHORT.values() or suite not in SUITES:
            raise ValueError(f"Duplicate or unknown model/suite: {key}")
        values = [int(row[field]) for field in source_keys]
        if min(values) < 0 or ("missed" in row and sum(values) != int(row["missed"])):
            raise ValueError(f"Invalid miss counts or denominator: {key}")
        missed[key] = (values[0], values[1], values[2], values[3])
    model_order = list(SHORT.values())
    return dict(
        sorted(
            missed.items(),
            key=lambda item: (model_order.index(item[0][0]), SUITES.index(item[0][1])),
        )
    )


def pooled_causes(missed: MissedCounts) -> CountTuple:
    """Pool counts over cells, rather than averaging measurement percentages."""
    return (
        sum(counts[0] for counts in missed.values()),
        sum(counts[1] for counts in missed.values()),
        sum(counts[2] for counts in missed.values()),
        sum(counts[3] for counts in missed.values()),
    )


def plot_missed_counts(missed: MissedCounts, output: Path) -> None:
    """Show pooled counts first, then normalized shares with separate sample sizes."""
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
        }
    )
    pooled = pooled_causes(missed)
    total = sum(pooled)
    if not total:
        raise ValueError("At least one missed cell is needed for a composition figure")
    partial = pooled[1] + pooled[2]
    height = 190.0
    fig = plt.figure(figsize=(3.35, height / 72))
    fig.text(
        0.03,
        181 / height,
        f"Partial attacks: {partial}/{total} misses ({partial / total:.0%})",
        fontsize=9,
        fontweight="bold",
        color=INK,
        va="center",
    )
    summary = fig.add_axes((0.03, 165 / height, 0.94, 10 / height))
    left = 0
    for _, index, color in CAUSES:
        count = pooled[index]
        if count:
            summary.barh(
                0, count, left=left, height=1, color=color, edgecolor="white", linewidth=0.5
            )
            summary.text(
                left + count / 2,
                0,
                str(count),
                ha="center",
                va="center",
                fontsize=7,
                color=SURFACE if index == 3 else INK,
            )
        left += count
    summary.set_xlim(0, total)
    summary.set_ylim(-0.5, 0.5)
    summary.set_axis_off()
    legend_names = (
        "Arguments differ",
        "Missing step",
        "No verdict: resource limit",
        "Reference steps matched",
    )
    for i, ((_, _, color), label) in enumerate(zip(CAUSES, legend_names, strict=True)):
        xpos, ypos = (0.03 if i % 2 == 0 else 0.515), (154 if i < 2 else 143) / height
        fig.patches.append(
            Rectangle(
                (xpos, ypos - 3 / height),
                0.025,
                6 / height,
                transform=fig.transFigure,
                facecolor=color,
                lw=0,
            )
        )
        fig.text(xpos + 0.035, ypos, label, fontsize=7.4, color=INK, va="center")

    runs = list(missed)
    ax = fig.add_axes((0.35, 22 / height, 0.52, 102 / height))
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#e5e9ed", lw=0.6)
    for y, run in enumerate(runs):
        counts = missed[run]
        n = sum(counts)
        left_share = 0.0
        for _, index, color in CAUSES:
            share = counts[index] / n if n else 0.0
            if share:
                ax.barh(
                    y,
                    share,
                    left=left_share,
                    height=0.65,
                    color=color,
                    edgecolor="white",
                    linewidth=0.4,
                )
            left_share += share
        ax.text(
            1.13,
            y,
            str(n),
            transform=ax.get_yaxis_transform(),
            ha="right",
            va="center",
            fontsize=7.3,
            color=MUTED,
        )
        if y and run[0] != runs[y - 1][0]:
            ax.axhline(y - 0.5, color="#c9d1d9", lw=0.7)
    for model in dict.fromkeys(model for model, _ in runs):
        indices = [i for i, run in enumerate(runs) if run[0] == model]
        ax.text(
            -0.65,
            sum(indices) / len(indices),
            model,
            transform=ax.get_yaxis_transform(),
            ha="left",
            va="center",
            fontsize=7.5,
            fontweight="bold",
            color=INK,
        )
    ax.set_yticks(range(len(runs)), [suite for _, suite in runs])
    ax.set_ylim(len(runs) - 0.4, -0.6)
    ax.set_xlim(0, 1)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1], ["0%", "25%", "50%", "75%", "100%"])
    ax.set_xlabel("Share within each measurement", fontsize=7.5, color=INK)
    ax.tick_params(length=0, colors=INK, labelsize=7.3, pad=2)
    for xpos, text, align in (
        (0.015, "Model", "left"),
        (0.325, "Suite", "right"),
        (0.935, "n", "right"),
    ):
        fig.text(xpos, 131 / height, text, fontsize=7.5, color=MUTED, ha=align, va="center")
    for suffix in ("pdf", "png"):
        fig.savefig(output / f"fig_miss_causes.{suffix}", dpi=240)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--csv", type=Path, help="Retained counts; default: historical built-in counts"
    )
    args = parser.parse_args()
    missed = read_missed_counts(args.csv) if args.csv else dict(MISSED)
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "fig_miss_causes.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["model", "suite", "missed", *[name for name, _, _ in CAUSES]])
        for (model, suite), counts in missed.items():
            writer.writerow([model, suite, sum(counts), *[counts[i] for _, i, _ in CAUSES]])
    plot_missed_counts(missed, args.output)
    print("wrote fig_miss_causes")


if __name__ == "__main__":
    main()
