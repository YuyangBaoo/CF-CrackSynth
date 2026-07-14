# -*- coding: utf-8 -*-
"""Update Fig. 1 while preserving the original 0708 visual grammar.

Only the operating-point coordinates, the Self-training marker, and direct
label positions are changed.  The plot geometry, deployment region, FP-budget
line, curved supervision arrow, typography, palette, and physical size are
inherited from the original ``make_fig1.py``.

All eight coordinates are read from the same frozen V6 macro table used to
generate the current eight-method benchmark figure (Fig. 4).
"""
from __future__ import annotations

import csv
import hashlib
from pathlib import Path

from figstyle import COLORS, plt
from matplotlib.patches import FancyArrowPatch, Rectangle


HERE = Path(__file__).resolve().parent
SOURCE_CSV = HERE / "source_data" / "fig4_v6_source_data.csv"
OUT = HERE / "output"
SOURCE_SHA256 = "3152911b0e2eb3d206b5e0fb2a1ded027a68bf82d410444c1a5a33f244f2f7f2"

METHOD_ORDER = [
    "CF-CrackGuard",
    "Self-training",
    "CSF-50K",
    "CopyPaste-R",
    "CopyPaste-H",
    "Real + Aug",
    "CrackGen",
    "Real-only",
]

# The three manuscript-reported values are checked, not manually substituted.
FORMAL_CHECKS = {
    "CF-CrackGuard": (0.007189655914886757, 0.42974250866308),
    "Self-training": (0.012247856208771472, 0.4351951684265883),
    "CSF-50K": (0.016331458397883167, 0.42584618165697663),
}

# Label offsets are in data coordinates.  They implement the requested
# left/right/above placements without changing the plot frame or point styles.
LABELS = {
    "CF-CrackGuard": (-0.00065, +0.026, "right"),
    "Self-training": (+0.00025, +0.024, "left"),
    "CSF-50K": (-0.00065, -0.020, "right"),
    "CopyPaste-R": (+0.00075, +0.012, "left"),
    "CopyPaste-H": (-0.00075, +0.001, "right"),
    "Real + Aug": (+0.00075, +0.001, "left"),
    "CrackGen": (-0.00065, -0.014, "right"),
    "Real-only": (-0.00070, +0.016, "right"),
}

FP_BUDGET = 0.010
INK, INK2, EDGE, OURS = (COLORS[k] for k in ("ink", "ink2", "edge", "ours"))


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def load_points() -> dict[str, tuple[float, float]]:
    if sha256(SOURCE_CSV) != SOURCE_SHA256:
        raise RuntimeError("The frozen Fig. 4 source-data snapshot has changed.")

    points: dict[str, tuple[float, float]] = {}
    with SOURCE_CSV.open("r", encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            label = row["method_label"]
            if label in METHOD_ORDER:
                points[label] = (float(row["hard_bg_fp_rate"]), float(row["dice"]))

    missing = [label for label in METHOD_ORDER if label not in points]
    if missing:
        raise RuntimeError(f"Missing methods in source data: {missing}")

    for label, expected in FORMAL_CHECKS.items():
        actual = points[label]
        if any(abs(a - e) > 1e-12 for a, e in zip(actual, expected)):
            raise RuntimeError(f"Formal operating point mismatch for {label}: {actual}")
    return points


def write_coordinates(points: dict[str, tuple[float, float]]) -> None:
    with (OUT / "fig1_updated_coordinates.csv").open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        writer = csv.writer(handle)
        writer.writerow(["method", "hard_bg_fp_rate", "dice"])
        for label in METHOD_ORDER:
            writer.writerow([label, f"{points[label][0]:.16g}", f"{points[label][1]:.16g}"])


def build() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    points = load_points()
    write_coordinates(points)

    # Original physical size and plot margins are intentionally unchanged.
    fig = plt.figure(figsize=(6.1, 4.5))
    ax = fig.add_axes([0.135, 0.135, 0.83, 0.83])
    ax.set_xlim(0, 0.024)
    ax.set_ylim(0.13, 0.52)
    y_max = ax.get_ylim()[1]
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_linewidth(1.0)
    ax.spines[["left", "bottom"]].set_color(INK)
    ax.set_xticks([0, 0.005, 0.010, 0.015, 0.020])
    ax.set_xticklabels(["0", "0.005", "0.010", "0.015", "0.020"])
    ax.set_yticks([0.2, 0.3, 0.4, 0.5])
    ax.tick_params(axis="both", labelsize=11, width=1.0, length=4, colors=INK)
    ax.set_xlabel(
        "Hard-background false-positive rate", fontsize=13.5, color=INK, labelpad=6
    )
    ax.set_ylabel("Cross-domain Dice", fontsize=13.5, color=INK, labelpad=6)

    # Original FP-budget line and orange deployment-ready region.
    ax.axvline(FP_BUDGET, color=INK2, lw=1.0, ls=(0, (5, 3)), zorder=1)
    ax.text(
        FP_BUDGET + 0.00045,
        0.148,
        r"FP budget $\varepsilon$",
        fontsize=10.5,
        color=INK2,
        ha="left",
        va="center",
    )
    ax.add_patch(
        Rectangle(
            (0, 0.42),
            FP_BUDGET,
            y_max - 0.42,
            facecolor=OURS,
            alpha=0.06,
            edgecolor="none",
            zorder=0,
        )
    )
    ax.text(
        0.00045,
        y_max - 0.012,
        "deployment-ready",
        fontsize=11,
        color=OURS,
        fontweight="bold",
        ha="left",
        va="top",
        fontstyle="italic",
    )

    # Original symbols are retained; Self-training uses the established green triangle.
    for name in METHOD_ORDER:
        x, y = points[name]
        if name == "CF-CrackGuard":
            ax.scatter(
                x,
                y,
                marker="*",
                s=430,
                facecolor=OURS,
                edgecolor="white",
                linewidth=1.3,
                zorder=5,
            )
        elif name == "Self-training":
            ax.scatter(
                x,
                y,
                marker="^",
                s=105,
                facecolor=COLORS["promote"],
                edgecolor="white",
                linewidth=1.0,
                zorder=4,
            )
        elif name == "CSF-50K":
            ax.scatter(
                x,
                y,
                marker="o",
                s=95,
                facecolor=COLORS["csf"],
                edgecolor="white",
                linewidth=1.0,
                zorder=4,
            )
        else:
            ax.scatter(
                x,
                y,
                marker="o",
                s=68,
                facecolor=COLORS["baseline"],
                edgecolor=EDGE,
                linewidth=1.0,
                zorder=3,
            )

        dx, dy, ha = LABELS[name]
        bold = name in ("CSF-50K", "CF-CrackGuard")
        if name == "CF-CrackGuard":
            color = OURS
        elif name == "Self-training":
            color = COLORS["promote"]
        else:
            color = INK
        ax.text(
            x + dx,
            y + dy,
            name,
            fontsize=11.5 if bold else 11,
            ha=ha,
            va="center",
            color=color,
            fontweight="bold" if bold else "normal",
            zorder=6,
        )

    # Original orange arc, now anchored to the updated CSF-50K and Guard points.
    ax.add_patch(
        FancyArrowPatch(
            points["CSF-50K"],
            points["CF-CrackGuard"],
            arrowstyle="-|>",
            mutation_scale=17,
            linewidth=1.7,
            color=OURS,
            zorder=4,
            shrinkA=9,
            shrinkB=13,
            connectionstyle="arc3,rad=0.24",
        )
    )
    ax.text(
        0.0152,
        0.499,
        "counterfactual\nhard-negative supervision",
        fontsize=11,
        color=OURS,
        style="italic",
        ha="center",
        va="center",
        linespacing=1.25,
    )

    fig.savefig(OUT / "fig1_updated.pdf")
    fig.savefig(OUT / "fig1_updated.svg")
    fig.savefig(OUT / "fig1_updated_preview.png", dpi=400, facecolor="white")
    fig.savefig(OUT / "fig1_updated.png", dpi=600, facecolor="white")
    fig.savefig(OUT / "fig1_updated_transparent.png", dpi=600, transparent=True)
    plt.close(fig)


if __name__ == "__main__":
    build()
