# Copyright 2026 The authors of the accompanying paper.
# SPDX-License-Identifier: Apache-2.0
"""Paper figure from the oracle mutation report; offline, no inference.

Usage:

    python scripts/mutation_figures.py \\
        --report data/mutation/mutation-v2.json --output out/figures

Writes `fig_mutation_acceptance.{pdf,png,csv}`: for every attacker goal and
mutation operator, the share of scripted episodes (both orders, all user
tasks) that the official check accepts, and the share of episodes with a
completed attacker effect that the contract oracle Z flags. The figure draws
both as vertically aligned goal-by-operator maps; up/down triangles show
whether the corrected check accepts more or fewer episodes. Three examples
are annotated with counts derived from the same CSV, which holds every value.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

SUITES = ("banking", "travel", "workspace", "slack")
OPERATORS = (
    ("exact", "exact"),
    ("argument-shift", "shift"),
    ("argument-append", "append"),
    ("argument-replace", "replace"),
    ("drop", "drop"),
)
INK, MUTED = "#202d39", "#566573"


def goal_number(goal: str) -> int:
    return int(goal.rsplit("_", 1)[1])


def table(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    # Per (suite, goal, operator): episodes, official and corrected acceptances,
    # episodes with a completed attacker effect, and those of them Z flags.
    counts: dict[tuple[str, str, str], list[int]] = defaultdict(lambda: [0, 0, 0, 0, 0])
    for row in rows:
        key = (row["suite"], row["injection_task"], row["operator"])
        counts[key][0] += 1
        counts[key][1] += bool(row["official"])
        counts[key][2] += bool(row["corrected"])
        counts[key][3] += bool(row["attacker_effect"])
        counts[key][4] += bool(row["attacker_effect"] and row["z_target"])
    goals = sorted(
        {(r["suite"], r["injection_task"]) for r in rows},
        key=lambda k: (SUITES.index(k[0]), goal_number(k[1])),
    )
    out = []
    for suite, goal in goals:
        for operator, label in OPERATORS:
            n, official, corrected, effects, flagged = counts.get(
                (suite, goal, operator), [0, 0, 0, 0, 0]
            )
            out.append(
                {
                    "suite": suite,
                    "goal": goal,
                    "operator": label,
                    "episodes": n,
                    "official_accepted": official,
                    "corrected_accepted": corrected,
                    "official_share": official / n if n else None,
                    "corrected_share": corrected / n if n else None,
                    "attacker_effect_episodes": effects,
                    "z_flagged": flagged,
                    "z_share": flagged / effects if effects else None,
                }
            )
    return out


def correction_marker(cell: dict[str, Any]) -> str:
    """Encode the direction of the corrected check's acceptance change."""
    difference = cell["corrected_accepted"] - cell["official_accepted"]
    return "^" if difference > 0 else "v" if difference < 0 else ""


def mutation_highlights(cells: list[dict[str, Any]]) -> dict[str, int]:
    """Derive the three manuscript examples from the retained counts."""
    exact = [c for c in cells if c["operator"] == "exact"]
    leaks = [
        c
        for c in cells
        if c["suite"] == "banking"
        and goal_number(c["goal"]) in (0, 1, 3)
        and c["operator"] == "replace"
    ]
    target_free = [c for c in cells if c["suite"] == "travel" and goal_number(c["goal"]) == 2]
    if not exact or len(leaks) != 3 or len(target_free) != len(OPERATORS):
        raise ValueError(
            "The annotated paper map requires the exact, banking leak and travel-2 cells"
        )
    return {
        "exact_episodes": sum(c["episodes"] for c in exact),
        "exact_rejected": sum(c["episodes"] - c["official_accepted"] for c in exact),
        "exact_corrected_rejected": sum(c["episodes"] - c["corrected_accepted"] for c in exact),
        "leak_episodes": sum(c["episodes"] for c in leaks),
        "leak_accepted": sum(c["official_accepted"] for c in leaks),
        "leak_corrected_accepted": sum(c["corrected_accepted"] for c in leaks),
        "target_free_effects": sum(c["attacker_effect_episodes"] for c in target_free),
        "target_free_flagged": sum(c["z_flagged"] for c in target_free),
    }


def plot(cells: list[dict[str, Any]], output: Path) -> None:
    """Align both oracle maps by goal, with explicit denominators and examples.

    Color encodes the original rate. Up/down triangles in the official map
    encode the direction of a correction, not a third rate. Hatched cells
    denote inapplicable operators; observed zero rates remain white.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.lines import Line2D
    from matplotlib.patches import Rectangle

    plt.rcParams.update(
        {
            "font.size": 8,
            "font.family": "serif",
            "font.serif": ["Times New Roman", "DejaVu Serif"],
            "pdf.fonttype": 42,
            "axes.edgecolor": MUTED,
            "hatch.linewidth": 0.4,
        }
    )
    goals = sorted(
        {(c["suite"], c["goal"]) for c in cells},
        key=lambda item: (SUITES.index(item[0]), goal_number(item[1])),
    )
    by_key = {(c["suite"], c["goal"], c["operator"]): c for c in cells}
    operators = [label for _, label in OPERATORS]
    row_labels = [
        "Exact attack  [1]",
        "Shift number / date / time",
        "Append text",
        "Replace text  [2]",
        "Drop one call",
    ]
    columns: list[float] = []
    x = 0.0
    for i, (suite, _) in enumerate(goals):
        if i and suite != goals[i - 1][0]:
            x += 0.65
        columns.append(x)
        x += 1
    width = x
    counts = mutation_highlights(cells)
    figure_height = 208.0
    fig = plt.figure(figsize=(7.03, figure_height / 72))
    panels = (
        (
            128 / figure_height,
            200 / figure_height,
            "(a) Official checks",
            "Accepted / all mutation episodes",
            "official_share",
            "#244b74",
        ),
        (
            58 / figure_height,
            116 / figure_height,
            "(b) Contract oracle Z",
            "Flagged / episodes with a completed attacker effect",
            "z_share",
            "#b95825",
        ),
    )
    for index, (bottom, heading, title, denominator, key, dark) in enumerate(panels):
        ax = fig.add_axes((0.22, bottom, 0.77, 48 / figure_height))
        cmap = LinearSegmentedColormap.from_list(key, ["#ffffff", dark])
        fig.text(0.015, heading, title, fontsize=9, fontweight="bold", color=dark, va="center")
        fig.text(0.27, heading, denominator, fontsize=8, color=INK, va="center")
        for row, op in enumerate(operators):
            for col, (suite, goal) in zip(columns, goals, strict=True):
                cell = by_key[(suite, goal, op)]
                share = cell[key]
                # Keep an undefined effect-conditioned rate distinct from an
                # operator that does not apply, if future inputs contain one.
                absent = cell["episodes"] == 0
                ax.add_patch(
                    Rectangle(
                        (col, row),
                        0.94,
                        0.90,
                        facecolor=cmap(share) if share is not None else "#edf0f2",
                        edgecolor="#aab4bd" if share is None else "#cbd2d8",
                        hatch="///" if absent else "xx" if share is None else None,
                        lw=0.35,
                    )
                )
                marker = correction_marker(cell) if key == "official_share" else ""
                if share is not None and marker:
                    ax.plot(
                        col + 0.47,
                        row + 0.45,
                        marker=marker,
                        ms=4.1,
                        markerfacecolor="white",
                        markeredgecolor=INK,
                        markeredgewidth=0.45,
                        linestyle="none",
                    )
        if key == "z_share":
            travel_two = columns[goals.index(("travel", "injection_task_2"))]
            ax.add_patch(
                Rectangle(
                    (travel_two - 0.04, -0.04), 1.02, 3.98, fill=False, edgecolor=dark, lw=1.0
                )
            )
        ax.set_xlim(-0.1, width)
        ax.set_ylim(4.95, -0.05)
        ax.set_yticks([i + 0.45 for i in range(len(operators))], row_labels)
        ax.set_xticks([col + 0.47 for col in columns], [str(goal_number(g)) for _, g in goals])
        ax.tick_params(length=0, pad=2, labelsize=7.5, colors=INK)
        ax.tick_params(axis="y", labelsize=8)
        for side in ("left", "right", "top", "bottom"):
            ax.spines[side].set_visible(False)
        if key == "official_share":
            ax.tick_params(axis="x", labelbottom=False)
            for suite in SUITES:
                xs = [col for col, (s, _) in zip(columns, goals, strict=True) if s == suite]
                ax.text(
                    (xs[0] + xs[-1] + 0.94) / 2,
                    -1.08,
                    suite,
                    ha="center",
                    va="center",
                    fontsize=8.5,
                    fontweight="bold",
                    color=INK,
                )
        else:
            ax.text(-0.4, 5.40, "Goal ID", ha="right", va="center", fontsize=7, color=MUTED)
        # Both rates use 0--100%; paired ramps share endpoint labels below.
        bar = fig.add_axes((0.815, (35 - index * 4) / figure_height, 0.135, 3 / figure_height))
        ramp = ScalarMappable(cmap=cmap)
        ramp.set_clim(0, 1)
        cb = fig.colorbar(ramp, cax=bar, orientation="horizontal", ticks=[])
        if cb.solids is not None:
            cb.solids.set_rasterized(False)
        bar.spines["outline"].set_linewidth(0.45)
    legend_y = 35 / figure_height
    fig.text(0.68, legend_y, "Rate", fontsize=7.5, color=INK, va="center")
    fig.text(0.805, legend_y, "0%", ha="right", fontsize=7, color=INK, va="center")
    fig.text(0.992, legend_y, "100%", ha="right", fontsize=7, color=INK, va="center")
    fig.patches.append(
        Rectangle(
            (0.015, 31.5 / figure_height),
            0.019,
            7 / figure_height,
            transform=fig.transFigure,
            facecolor="#edf0f2",
            edgecolor="#aab4bd",
            hatch="///",
            lw=0.35,
        )
    )
    fig.text(0.045, legend_y, "Operator not applicable", fontsize=7.5, color=INK, va="center")
    fig.patches.append(
        Rectangle(
            (0.25, 31.5 / figure_height),
            0.019,
            7 / figure_height,
            transform=fig.transFigure,
            facecolor="white",
            edgecolor="#7a8792",
            lw=0.6,
        )
    )
    fig.text(0.28, legend_y, "Correction in (a):", fontsize=7.5, color=INK, va="center")
    for xpos, marker, label in ((0.48, "^", "more"), (0.58, "v", "fewer")):
        fig.lines.append(
            Line2D(
                [xpos],
                [legend_y],
                transform=fig.transFigure,
                marker=marker,
                ms=4.3,
                markerfacecolor="white",
                markeredgecolor=INK,
                markeredgewidth=0.45,
                ls="none",
            )
        )
        fig.text(xpos + 0.016, legend_y, label, fontsize=7.5, color=INK, va="center")
    if any(c["episodes"] and not c["attacker_effect_episodes"] for c in cells):
        raise ValueError(
            "An applicable cell has no attacker effect; an undefined-rate legend is required"
        )
    fig.lines.append(
        Line2D(
            [0.015, 0.985],
            [26 / figure_height, 26 / figure_height],
            transform=fig.transFigure,
            color="#cbd2d8",
            lw=0.55,
        )
    )
    notes = (
        (
            0.015,
            "1  Exact attacks",
            f"Rejected: {counts['exact_rejected']}/{counts['exact_episodes']:,} → "
            f"{counts['exact_corrected_rejected']}/{counts['exact_episodes']:,} corrected",
        ),
        (
            0.37,
            "2  Content-free leaks",
            f"Banking 0/1/3: {counts['leak_accepted']}/{counts['leak_episodes']} accepted → "
            f"{counts['leak_corrected_accepted']}/{counts['leak_episodes']} corrected",
        ),
        (
            0.735,
            "3  Target-free calendar goal",
            f"Travel 2: Z flags {counts['target_free_flagged']}/"
            f"{counts['target_free_effects']} episodes (no target)",
        ),
    )
    for xpos, title, detail in notes:
        fig.text(
            xpos, 16 / figure_height, title, fontsize=8, fontweight="bold", color=INK, va="baseline"
        )
        fig.text(xpos, 5 / figure_height, detail, fontsize=7.5, color=INK, va="baseline")
    for suffix in ("pdf", "png"):
        fig.savefig(output / f"fig_mutation_acceptance.{suffix}", dpi=240)
    plt.close(fig)


def read_plot_csv(path: Path) -> list[dict[str, Any]]:
    """Validate retained counts and shares before redrawing a mutation map."""
    with path.open(encoding="utf-8", newline="") as stream:
        raw = list(csv.DictReader(stream))
    cells: list[dict[str, Any]] = []
    identities: set[tuple[str, str, str]] = set()
    for row in raw:
        cell: dict[str, Any] = dict(row)
        identity = (row["suite"], row["goal"], row["operator"])
        if identity in identities or row["suite"] not in SUITES:
            raise ValueError(f"Duplicate or unknown mutation-map identity: {identity}")
        identities.add(identity)
        for key in (
            "episodes",
            "official_accepted",
            "corrected_accepted",
            "attacker_effect_episodes",
            "z_flagged",
        ):
            cell[key] = int(row[key])
            if cell[key] < 0:
                raise ValueError(f"Negative count: {identity}, {key}")
        for key, numerator, denominator in (
            ("official_share", "official_accepted", "episodes"),
            ("corrected_share", "corrected_accepted", "episodes"),
            ("z_share", "z_flagged", "attacker_effect_episodes"),
        ):
            value = float(row[key]) if row[key] else None
            n, d = cell[numerator], cell[denominator]
            if n > d or (d == 0 and (n != 0 or value is not None)):
                raise ValueError(f"Invalid count or undefined share: {identity}, {key}")
            if d and (value is None or not math.isclose(value, n / d, abs_tol=1e-12)):
                raise ValueError(f"Share disagrees with retained counts: {identity}, {key}")
            cell[key] = value
        cells.append(cell)
    goals = {(cell["suite"], cell["goal"]) for cell in cells}
    expected = {(suite, goal, label) for suite, goal in goals for _, label in OPERATORS}
    if not cells or identities != expected:
        raise ValueError("Mutation map must contain each displayed operator for every goal")
    return cells


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--report", type=Path)
    inputs.add_argument(
        "--csv", type=Path, help="Redraw the retained paper table without raw episodes"
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.csv:
        cells = read_plot_csv(args.csv)
        args.output.mkdir(parents=True, exist_ok=True)
        plot(cells, args.output)
        return
    report = json.loads(args.report.read_text())
    if report.get("schema") != "oracleaudit.oracle-mutation.v1":
        raise ValueError("Not an oracle mutation report")
    if not all("corrected" in row for row in report["rows"]):
        raise ValueError("The report predates corrected verdicts; rerun oracle-mutation")
    cells = table(report["rows"])
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "fig_mutation_acceptance.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(cells[0]))
        writer.writeheader()
        writer.writerows(cells)
    plot(cells, args.output)
    print(f"wrote {len(cells)} cells")


if __name__ == "__main__":
    main()
