#!/usr/bin/env python3
"""Rebuild the final quantitative manuscript figures 4--10.

The script deliberately preserves the established Times New Roman typography,
method palette, and panel logic. It does not train models or modify the Word
manuscript. Quantitative panels read the frozen V6 CSV package; unchanged
baseline run tables are read from the retained figure-input snapshot.

The current manuscript's Fig. 1 is a later two-panel graphic that is preserved
as an exact PNG but has no matching source script. Fig. 12 is maintained by
``make_fig12_scale_consistent.py``. Consequently, this entry point intentionally
renders only Fig. 4 through Fig. 10.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.patches import FancyArrowPatch, Patch
import numpy as np
import pandas as pd
from PIL import Image


RELEASE_ROOT = Path(__file__).resolve().parents[2]
FIG_ROOT = RELEASE_ROOT / "figures"
V6 = RELEASE_ROOT / "results"
MAIN = FIG_ROOT / "regenerated"
SOURCE = FIG_ROOT / "regenerated_source_data"
QA = RELEASE_ROOT / "verification"

PNG_DPI = 300
PALETTE = {
    "guard": "#2A7F8F",
    "guard_dark": "#175A66",
    "self_training": "#009E73",
    "csf": "#D1902F",
    "neutral_dark": "#3E4A50",
    "neutral_mid": "#82949D",
    "neutral": "#AEBBC1",
    "neutral_light": "#D4DADC",
    "grid": "#E5E9EB",
    "soft_region": "#EEF2F3",
    "red": "#B85C57",
    "red_light": "#D79A96",
    "blue": "#4E79A7",
    "gold": "#E5A32E",
}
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
METHOD_LABELS = {
    "cf_crackguard_native_safe_v6": "CF-CrackGuard",
    "self_training_uda": "Self-training",
    "csf50k_full40k": "CSF-50K",
    "copypaste_random4k": "CopyPaste-R",
    "copypaste_hard4k": "CopyPaste-H",
    "real_aug": "Real + Aug",
    "crackgen_rrt_controlnet": "CrackGen",
    "real_only": "Real-only",
}
METHOD_COLORS = {
    "CF-CrackGuard": PALETTE["guard"],
    "Self-training": PALETTE["self_training"],
    "CSF-50K": PALETTE["csf"],
    "CopyPaste-R": "#9BAAAF",
    "CopyPaste-H": "#84979F",
    "Real + Aug": "#BEC7CB",
    "CrackGen": "#AEB9BE",
    "Real-only": "#D0D6D9",
    "Hard negatives only": "#66777F",
}
TARGET_ORDER = ["cracktree260", "crack500", "crackls315", "cfd", "s2ds_crack"]
TARGET_LABELS = {
    "cracktree260": "CrackTree260",
    "crack500": "CRACK500",
    "crackls315": "CrackLS315",
    "cfd": "CFD",
    "s2ds_crack": "S2DS-crack",
}
PHYSICAL_IN = {
    "fig1": (5.55, 3.85),
    "fig4": (7.00, 4.40),
    "fig5": (7.00, 4.85),
    "fig6": (7.00, 4.00),
    "fig7": (6.10, 3.55),
    "fig8": (7.00, 5.05),
    "fig9": (7.00, 4.65),
    "fig10": (7.00, 3.95),
    "fig12": (7.20, 8.20),
}


def setup_style() -> None:
    times_path = Path(font_manager.findfont("Times New Roman", fallback_to_default=False))
    if not times_path.exists():
        raise RuntimeError("Times New Roman is unavailable")
    mpl.rcParams.update(
        {
            "font.family": "Times New Roman",
            "font.size": 8.8,
            "axes.titlesize": 10.0,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.2,
            "xtick.labelsize": 8.4,
            "ytick.labelsize": 8.4,
            "legend.fontsize": 8.3,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.82,
            "axes.edgecolor": PALETTE["neutral_dark"],
            "text.color": PALETTE["neutral_dark"],
            "xtick.color": PALETTE["neutral_dark"],
            "ytick.color": PALETTE["neutral_dark"],
            "legend.frameon": False,
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "figure.facecolor": "none",
            "axes.facecolor": "none",
            "savefig.facecolor": "none",
            "savefig.transparent": True,
        }
    )


def ensure_dirs() -> None:
    for path in (MAIN, SOURCE, QA):
        path.mkdir(parents=True, exist_ok=True)


def style_grid(ax: plt.Axes, axis: str = "x") -> None:
    ax.grid(True, axis=axis, color=PALETTE["grid"], linewidth=0.62)
    ax.set_axisbelow(True)


def panel_letter(ax: plt.Axes, letter: str, x: float = -0.11, y: float = 1.025) -> None:
    ax.text(x, y, letter, transform=ax.transAxes, fontsize=10.4, fontweight="bold", va="bottom")


def export_figure(fig: plt.Figure, stem: str) -> None:
    width, height = PHYSICAL_IN[stem]
    fig.set_size_inches(width, height, forward=True)
    fig.patch.set_alpha(0)
    for ax in fig.axes:
        ax.patch.set_alpha(0)
    fig.savefig(MAIN / f"{stem}.png", dpi=PNG_DPI, transparent=True, bbox_inches=None, pad_inches=0)
    fig.savefig(MAIN / f"{stem}.svg", transparent=True, bbox_inches=None, pad_inches=0)
    fig.savefig(MAIN / f"{stem}.pdf", transparent=True, bbox_inches=None, pad_inches=0)
    fig.savefig(
        MAIN / f"{stem}.tiff",
        dpi=600,
        transparent=False,
        facecolor="white",
        edgecolor="white",
        bbox_inches=None,
        pad_inches=0,
        pil_kwargs={"compression": "tiff_lzw"},
    )
    plt.close(fig)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def read_run_data() -> pd.DataFrame:
    runs = pd.read_csv(V6 / "main_benchmark" / "run_level_600.csv")
    if len(runs) != 600:
        raise RuntimeError(f"Expected 600 frozen run rows, found {len(runs)}")
    return runs


def cell_means(runs: pd.DataFrame) -> pd.DataFrame:
    metrics = [
        "dice",
        "cldice",
        "boundary_f1",
        "pixel_ap",
        "fp_rate",
        "hard_bg_fp_rate",
        "dice_at_fp_010",
        "cldice_at_fp_010",
    ]
    agg = runs.groupby(["method_label", "source", "target"], as_index=False)[metrics].mean()
    return agg


def off_diagonal(cells: pd.DataFrame) -> pd.DataFrame:
    return cells[cells["source"] != cells["target"]].copy()


def macro_table(cells: pd.DataFrame) -> pd.DataFrame:
    metrics = [
        "dice",
        "cldice",
        "boundary_f1",
        "pixel_ap",
        "fp_rate",
        "hard_bg_fp_rate",
        "dice_at_fp_010",
        "cldice_at_fp_010",
    ]
    out = off_diagonal(cells).groupby("method_label", as_index=False)[metrics].mean()
    return out.set_index("method_label").loc[METHOD_ORDER].reset_index()


def make_fig1(macro: pd.DataFrame) -> None:
    source = macro[["method_label", "hard_bg_fp_rate", "dice"]].copy()
    source.to_csv(SOURCE / "fig1_v6_source_data.csv", index=False)
    fig, ax = plt.subplots(figsize=PHYSICAL_IN["fig1"])
    fig.subplots_adjust(left=0.16, right=0.965, top=0.90, bottom=0.19)
    offsets = {
        "CF-CrackGuard": (-9, -7, "right", "top"),
        "Self-training": (7, -7, "left", "top"),
        "CSF-50K": (7, -3, "left", "center"),
        "CopyPaste-R": (7, 4, "left", "bottom"),
        "CopyPaste-H": (-7, 4, "right", "bottom"),
        "Real + Aug": (7, -5, "left", "top"),
        "CrackGen": (-7, -5, "right", "top"),
        "Real-only": (-7, 3, "right", "bottom"),
    }
    for _, row in source.iterrows():
        label = row["method_label"]
        color = METHOD_COLORS[label]
        ax.scatter(
            row["hard_bg_fp_rate"],
            row["dice"],
            s=54 if label == "CF-CrackGuard" else 42,
            color=color,
            edgecolor="white",
            linewidth=0.7,
            marker="D" if label == "CF-CrackGuard" else "o",
            zorder=4,
        )
        dx, dy, ha, va = offsets[label]
        ax.annotate(label, (row["hard_bg_fp_rate"], row["dice"]), xytext=(dx, dy), textcoords="offset points", ha=ha, va=va, fontsize=8.3, color=color, fontweight="bold" if label == "CF-CrackGuard" else "normal")
    csf = source.set_index("method_label").loc["CSF-50K"]
    ours = source.set_index("method_label").loc["CF-CrackGuard"]
    arrow = FancyArrowPatch(
        (csf["hard_bg_fp_rate"], csf["dice"]),
        (ours["hard_bg_fp_rate"], ours["dice"]),
        arrowstyle="-|>",
        mutation_scale=10.5,
        connectionstyle="arc3,rad=0.24",
        color=PALETTE["csf"],
        linewidth=1.25,
        zorder=3,
    )
    ax.add_patch(arrow)
    x = source["hard_bg_fp_rate"].to_numpy(float)
    y = source["dice"].to_numpy(float)
    ax.set_xlim(max(0, x.min() - 0.0022), x.max() + 0.0030)
    ax.set_ylim(y.min() - 0.045, y.max() + 0.060)
    ax.set_xlabel("Hard-background false-positive rate")
    ax.set_ylabel("Cross-domain Dice")
    style_grid(ax, "both")
    export_figure(fig, "fig1")


def make_fig4(macro: pd.DataFrame) -> None:
    source = macro.copy()
    source.to_csv(SOURCE / "fig4_v6_source_data.csv", index=False)
    fig, axes = plt.subplots(2, 2, figsize=PHYSICAL_IN["fig4"])
    fig.subplots_adjust(left=0.155, right=0.985, top=0.93, bottom=0.12, hspace=0.46, wspace=0.33)
    panels = [
        ("dice", "Dice (higher is better)", "a"),
        ("cldice", "clDice (higher is better)", "b"),
        ("pixel_ap", "Pixel AP (higher is better)", "c"),
        ("hard_bg_fp_rate", "Hard-background FP rate (lower is better)", "d"),
    ]
    y = np.arange(len(METHOD_ORDER))
    fills = [METHOD_COLORS[m] for m in METHOD_ORDER]
    for ax, (metric, title, letter) in zip(axes.ravel(), panels):
        vals = source.set_index("method_label").loc[METHOD_ORDER, metric].to_numpy(float)
        ax.barh(y, vals, color=fills, edgecolor="white", linewidth=0.55, height=0.70)
        ax.invert_yaxis()
        ax.set_yticks(y)
        ax.set_yticklabels(METHOD_ORDER if ax in axes[:, 0] else [])
        ax.set_title(title, pad=5)
        ax.set_xlim(0, vals.max() * (1.22 if metric != "hard_bg_fp_rate" else 1.34))
        for yi, value in enumerate(vals):
            ax.text(value + ax.get_xlim()[1] * 0.012, yi, f"{value:.3f}" if metric != "hard_bg_fp_rate" else f"{value:.4f}", va="center", fontsize=7.8)
        style_grid(ax, "x")
        panel_letter(ax, letter, x=-0.16 if ax in axes[:, 0] else -0.10)
    export_figure(fig, "fig4")


def _heatmap(ax: plt.Axes, matrix: np.ndarray, title: str, letter: str, cmap, norm, fmt: str) -> None:
    masked = np.ma.masked_invalid(matrix)
    image = ax.imshow(masked, cmap=cmap, norm=norm, aspect="auto")
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            value = matrix[i, j]
            if np.isnan(value):
                ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, color="#F1F3F4", zorder=0))
                ax.text(j, i, "—", ha="center", va="center", fontsize=8.0, color=PALETTE["neutral_mid"])
            else:
                ax.text(j, i, format(value, fmt), ha="center", va="center", fontsize=7.4, color="white" if abs(norm(value) - 0.5) > 0.28 else PALETTE["neutral_dark"])
    ax.set_xticks(range(5))
    ax.set_xticklabels([TARGET_LABELS[t] for t in TARGET_ORDER], rotation=35, ha="right", fontsize=7.7)
    ax.set_yticks(range(5))
    ax.set_yticklabels([TARGET_LABELS[t] for t in TARGET_ORDER], fontsize=7.8)
    ax.set_title(title, pad=5)
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    panel_letter(ax, letter, x=-0.13, y=1.03)
    return image


def make_fig5(cells: pd.DataFrame) -> None:
    index = ["source", "target"]
    ours = cells[cells["method_label"] == "CF-CrackGuard"].set_index(index)
    csf = cells[cells["method_label"] == "CSF-50K"].set_index(index)
    rows = []
    for source in TARGET_ORDER:
        for target in TARGET_ORDER:
            if source == target:
                continue
            rows.append(
                {
                    "source": source,
                    "target": target,
                    "delta_dice": ours.loc[(source, target), "dice"] - csf.loc[(source, target), "dice"],
                    "delta_cldice": ours.loc[(source, target), "cldice"] - csf.loc[(source, target), "cldice"],
                    "delta_pixel_ap": ours.loc[(source, target), "pixel_ap"] - csf.loc[(source, target), "pixel_ap"],
                    "hard_fp_reduction": csf.loc[(source, target), "hard_bg_fp_rate"] - ours.loc[(source, target), "hard_bg_fp_rate"],
                }
            )
    source_df = pd.DataFrame(rows)
    source_df.to_csv(SOURCE / "fig5_v6_source_data.csv", index=False)
    fig, axes = plt.subplots(2, 2, figsize=PHYSICAL_IN["fig5"])
    fig.subplots_adjust(left=0.11, right=0.96, top=0.92, bottom=0.15, hspace=0.48, wspace=0.36)
    cmap = LinearSegmentedColormap.from_list("muted_div", [PALETTE["red"], "#F7F7F6", PALETTE["guard"]])
    panels = [
        ("delta_dice", "Δ Dice", "a", "+.02f"),
        ("delta_cldice", "Δ clDice", "b", "+.02f"),
        ("delta_pixel_ap", "Δ Pixel AP", "c", "+.02f"),
        ("hard_fp_reduction", "Hard-FP reduction", "d", "+.3f"),
    ]
    for ax, (metric, title, letter, fmt) in zip(axes.ravel(), panels):
        pivot = source_df.pivot(index="source", columns="target", values=metric).reindex(index=TARGET_ORDER, columns=TARGET_ORDER)
        arr = pivot.to_numpy(float)
        vmax = float(np.nanmax(np.abs(arr)))
        norm = TwoSlopeNorm(vmin=-vmax, vcenter=0.0, vmax=vmax)
        image = _heatmap(ax, arr, title, letter, cmap, norm, fmt)
        cbar = fig.colorbar(image, ax=ax, fraction=0.045, pad=0.025)
        cbar.ax.tick_params(labelsize=7.0, length=2)
    fig.text(0.52, 0.045, "Target dataset", ha="center", fontsize=9.0)
    fig.text(0.018, 0.54, "Source dataset", va="center", rotation=90, fontsize=9.0)
    export_figure(fig, "fig5")


def make_fig6(cells: pd.DataFrame) -> None:
    ours = off_diagonal(cells[cells["method_label"] == "CF-CrackGuard"]).set_index(["source", "target"])
    csf = off_diagonal(cells[cells["method_label"] == "CSF-50K"]).set_index(["source", "target"])
    rows = []
    for key in ours.index:
        rows.extend(
            [
                {"source": key[0], "target": key[1], "metric": "Dice", "effect": ours.loc[key, "dice"] - csf.loc[key, "dice"]},
                {"source": key[0], "target": key[1], "metric": "clDice", "effect": ours.loc[key, "cldice"] - csf.loc[key, "cldice"]},
                {"source": key[0], "target": key[1], "metric": "Pixel AP", "effect": ours.loc[key, "pixel_ap"] - csf.loc[key, "pixel_ap"]},
                {"source": key[0], "target": key[1], "metric": "Hard-FP reduction", "effect": csf.loc[key, "hard_bg_fp_rate"] - ours.loc[key, "hard_bg_fp_rate"]},
            ]
        )
    source_df = pd.DataFrame(rows)
    source_df.to_csv(SOURCE / "fig6_v6_source_data.csv", index=False)
    fig, axes = plt.subplots(2, 2, figsize=PHYSICAL_IN["fig6"])
    fig.subplots_adjust(left=0.155, right=0.985, top=0.92, bottom=0.14, hspace=0.50, wspace=0.34)
    for ax, metric, letter in zip(axes.ravel(), ["Dice", "clDice", "Pixel AP", "Hard-FP reduction"], "abcd"):
        part = source_df[source_df["metric"] == metric]
        means = part.groupby("target")["effect"].mean().reindex(TARGET_ORDER)
        y = np.arange(5)
        colors = [PALETTE["guard"] if value >= 0 else PALETTE["red_light"] for value in means]
        ax.barh(y, means, height=0.52, color=colors, edgecolor="white", linewidth=0.5, alpha=0.92)
        for yi, target in enumerate(TARGET_ORDER):
            vals = part[part["target"] == target].sort_values("source")["effect"].to_numpy(float)
            jitter = np.linspace(-0.16, 0.16, len(vals))
            ax.scatter(vals, yi + jitter, s=16, facecolor="white", edgecolor=PALETTE["neutral_dark"], linewidth=0.65, zorder=4)
            ax.text(means[target], yi - 0.34, f"{means[target]:+.3f}", ha="center", va="bottom", fontsize=7.3, color=PALETTE["guard_dark"] if means[target] >= 0 else PALETTE["red"])
        ax.axvline(0, color=PALETTE["neutral_dark"], lw=0.75)
        ax.set_yticks(y)
        ax.set_yticklabels([TARGET_LABELS[t] for t in TARGET_ORDER] if ax in axes[:, 0] else [])
        ax.invert_yaxis()
        ax.set_title(f"Δ {metric}" if metric != "Hard-FP reduction" else metric)
        ax.set_xlabel("Paired cell-mean change")
        style_grid(ax, "x")
        panel_letter(ax, letter, x=-0.16 if ax in axes[:, 0] else -0.10)
    export_figure(fig, "fig6")


def bootstrap_mean_ci(values: np.ndarray, seed: int, n_boot: int = 10000) -> tuple[float, float, float]:
    values = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(values), size=(n_boot, len(values)))
    boots = values[indices].mean(axis=1)
    return float(values.mean()), float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))


def make_fig7() -> None:
    data = pd.read_csv(V6 / "independent_froc" / "all_methods_minarea16.csv")
    mapping = {"main": "CF-CrackGuard", "csf50k_full40k": "CSF-50K", "self_training_full_v5": "Self-training"}
    data = data[(data["source"] != data["target"]) & data["method"].isin(mapping) & data["is_froc_grid"].astype(bool)].copy()
    data["method_label"] = data["method"].map(mapping)
    cell = data.groupby(["method_label", "threshold", "source", "target"], as_index=False)[["mean_fp_regions_per_image", "mean_gt_component_recall"]].mean()
    rows = []
    for mi, method in enumerate(["CF-CrackGuard", "CSF-50K", "Self-training"]):
        for ti, (threshold, part) in enumerate(cell[cell["method_label"] == method].groupby("threshold")):
            x_mean, x_low, x_high = bootstrap_mean_ci(part["mean_fp_regions_per_image"].to_numpy(float), 700 + mi * 20 + ti)
            y_mean, y_low, y_high = bootstrap_mean_ci(part["mean_gt_component_recall"].to_numpy(float), 900 + mi * 20 + ti)
            rows.append({"method_label": method, "threshold": threshold, "fp_mean": x_mean, "fp_ci95_low": x_low, "fp_ci95_high": x_high, "recall_mean": y_mean, "recall_ci95_low": y_low, "recall_ci95_high": y_high})
    summary = pd.DataFrame(rows).sort_values(["method_label", "fp_mean"])
    summary.to_csv(SOURCE / "fig7_v6_froc_summary.csv", index=False)
    budget_rows = []
    for method, part in summary.groupby("method_label"):
        part = part.sort_values("fp_mean")
        x = part["fp_mean"].to_numpy(float)
        y = part["recall_mean"].to_numpy(float)
        for budget in (5.0, 6.0):
            inside = x.min() <= budget <= x.max()
            budget_rows.append({"method_label": method, "fp_budget": budget, "within_sampled_curve": inside, "component_recall_interp": float(np.interp(budget, x, y)) if inside else np.nan})
    budgets = pd.DataFrame(budget_rows)
    budgets.to_csv(SOURCE / "fig7_v6_budget_interpolation.csv", index=False)
    fig, ax = plt.subplots(figsize=PHYSICAL_IN["fig7"])
    fig.subplots_adjust(left=0.14, right=0.97, top=0.875, bottom=0.205)
    markers = {"CF-CrackGuard": "o", "CSF-50K": "s", "Self-training": "^"}
    for method in ["CF-CrackGuard", "CSF-50K", "Self-training"]:
        part = summary[summary["method_label"] == method].sort_values("fp_mean")
        color = METHOD_COLORS[method]
        ax.fill_between(part["fp_mean"], part["recall_ci95_low"], part["recall_ci95_high"], color=color, alpha=0.085, linewidth=0)
        ax.plot(part["fp_mean"], part["recall_mean"], color=color, marker=markers[method], ms=5.0, lw=1.85 if method == "CF-CrackGuard" else 1.55, label=method, zorder=4)
    for budget in (5.0, 6.0):
        ax.axvline(budget, color="#9AA8AE", lw=0.85, ls=(0, (2.5, 2.2)))
        ax.text(budget, 0.985, f"FP={budget:.0f}", transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=8.7, color=PALETTE["neutral_mid"])
        for method in ["CF-CrackGuard", "CSF-50K", "Self-training"]:
            row = budgets[(budgets["method_label"] == method) & (budgets["fp_budget"] == budget)].iloc[0]
            if bool(row["within_sampled_curve"]):
                ax.scatter(budget, row["component_recall_interp"], marker=markers[method], s=42, facecolor="white", edgecolor=METHOD_COLORS[method], linewidth=1.1, zorder=8)
    ax.set_xlim(0, 15)
    ax.set_xticks(np.arange(0, 15.01, 2.5))
    y_min = max(0, summary["recall_ci95_low"].min() - 0.035)
    y_max = min(1, summary["recall_ci95_high"].max() + 0.025)
    ax.set_ylim(y_min, y_max)
    ax.set_xlabel("False-positive regions per image")
    ax.set_ylabel("Ground-truth component recall")
    ax.set_title("Independent target-test FROC", pad=7)
    style_grid(ax, "both")
    ax.legend(loc="lower right", bbox_to_anchor=(0.985, 0.035))
    export_figure(fig, "fig7")


def paired_effects(cells: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    guard = off_diagonal(cells[cells["method_label"] == "CF-CrackGuard"]).set_index(["source", "target"])
    rows = []
    specs = [
        ("dice", "Dice", 1.0),
        ("cldice", "clDice", 1.0),
        ("boundary_f1", "Boundary F1", 1.0),
        ("pixel_ap", "Pixel AP", 1.0),
        ("fp_rate", "Overall FP reduction", -1.0),
        ("hard_bg_fp_rate", "Hard-FP reduction", -1.0),
    ]
    for comparator_label, comparator_id in [("CSF-50K", "csf"), ("Self-training", "self")]:
        comparator = off_diagonal(cells[cells["method_label"] == comparator_label]).set_index(["source", "target"])
        for metric, metric_label, direction in specs:
            values = (guard[metric] - comparator[metric]) * direction
            for (source, target), value in values.items():
                rows.append({"source": source, "target": target, "metric": metric, "metric_label": metric_label, "comparator": comparator_id, "delta_favoring_guard": value})
    raw = pd.DataFrame(rows)
    summary_rows = []
    for si, ((metric_label, comparator), part) in enumerate(raw.groupby(["metric_label", "comparator"], sort=False)):
        mean, low, high = bootstrap_mean_ci(part["delta_favoring_guard"].to_numpy(float), 8100 + si)
        summary_rows.append({"metric_label": metric_label, "comparator": comparator, "mean": mean, "ci95_low": low, "ci95_high": high, "favorable_cells": int((part["delta_favoring_guard"] > 0).sum()), "n_cells": len(part)})
    return raw, pd.DataFrame(summary_rows)


def make_fig8(cells: pd.DataFrame, macro: pd.DataFrame) -> None:
    raw, summary = paired_effects(cells)
    raw.to_csv(SOURCE / "fig8_v6_paired_cell_effects.csv", index=False)
    summary.to_csv(SOURCE / "fig8_v6_paired_summary.csv", index=False)
    macro.to_csv(SOURCE / "fig8_v6_budget_macro.csv", index=False)
    fig = plt.figure(figsize=PHYSICAL_IN["fig8"])
    outer = fig.add_gridspec(2, 1, height_ratios=[1.22, 0.92], left=0.17, right=0.985, top=0.94, bottom=0.10, hspace=0.48)
    top = outer[0].subgridspec(1, 2, width_ratios=[4.5, 1.28], wspace=0.08)
    ax = fig.add_subplot(top[0, 0])
    ax_count = fig.add_subplot(top[0, 1], sharey=ax)
    order = ["Dice", "clDice", "Boundary F1", "Pixel AP", "Overall FP reduction", "Hard-FP reduction"]
    y = np.arange(len(order))[::-1]
    styles = {
        "csf": {"color": PALETTE["csf"], "marker": "s", "label": "vs CSF-50K", "offset": 0.12},
        "self": {"color": PALETTE["self_training"], "marker": "D", "label": "vs self-training", "offset": -0.12},
    }
    extents = []
    for comp, style in styles.items():
        part = summary[summary["comparator"] == comp].set_index("metric_label").loc[order]
        yp = y + style["offset"]
        means = part["mean"].to_numpy(float)
        lows = part["ci95_low"].to_numpy(float)
        highs = part["ci95_high"].to_numpy(float)
        ax.errorbar(means, yp, xerr=np.vstack([means-lows, highs-means]), fmt=style["marker"], ms=4.7, mfc=style["color"], mec="white", mew=0.5, color=style["color"], ecolor=style["color"], elinewidth=1.0, capsize=2.2, label=style["label"], zorder=4)
        counts = part["favorable_cells"].to_numpy(int)
        ax_count.barh(yp, counts, height=0.18, color=style["color"], alpha=0.86)
        for yy, count in zip(yp, counts):
            ax_count.text(count + 0.35, yy, str(count), va="center", fontsize=7.5, color=style["color"])
        extents.extend(lows.tolist() + highs.tolist())
    ax.axvline(0, color=PALETTE["neutral_dark"], lw=0.8)
    pad = (max(extents) - min(extents)) * 0.08
    ax.set_xlim(min(extents)-pad, max(extents)+pad)
    ax.set_yticks(y)
    ax.set_yticklabels(order)
    ax.set_xlabel("Paired cell-mean difference (positive favors CF-CrackGuard)")
    ax.set_title("Cross-domain paired effects", pad=6)
    style_grid(ax, "x")
    ax_count.set_xlim(0, 22)
    ax_count.set_xticks([0, 10, 20])
    ax_count.set_xlabel("Favorable\ncells / 20")
    ax_count.tick_params(axis="y", left=False, labelleft=False)
    ax_count.set_title("Cell consistency", pad=6)
    style_grid(ax_count, "x")
    ax.legend(loc="upper center", bbox_to_anchor=(0.56, 1.19), ncol=2)
    panel_letter(ax, "a", x=-0.20)
    bottom = outer[1].subgridspec(1, 2, wspace=0.22)
    for idx, (metric, title, letter) in enumerate([("dice_at_fp_010", "Dice", "b"), ("cldice_at_fp_010", "clDice", "c")]):
        bx = fig.add_subplot(bottom[0, idx])
        vals = macro.set_index("method_label").loc[METHOD_ORDER, metric].to_numpy(float)
        yy = np.arange(len(METHOD_ORDER))
        bx.barh(yy, vals, color=[METHOD_COLORS[m] for m in METHOD_ORDER], edgecolor="white", linewidth=0.5, height=0.68)
        bx.invert_yaxis()
        bx.set_yticks(yy)
        bx.set_yticklabels(METHOD_ORDER if idx == 0 else [])
        bx.set_xlim(0, vals.max() * 1.17)
        bx.set_title(title)
        bx.set_xlabel("Score at nominal FP ≤ 0.010")
        for yi, value in enumerate(vals):
            bx.text(value + bx.get_xlim()[1]*0.012, yi, f"{value:.3f}", va="center", fontsize=7.4)
        style_grid(bx, "x")
        panel_letter(bx, letter, x=-0.18 if idx == 0 else -0.10)
    export_figure(fig, "fig8")


def make_fig9() -> None:
    data = pd.read_csv(V6 / "rdd2022_stress_test" / "run_level_75.csv")
    labels = {
        "cf_crackguard_native_safe_v6": "CF-CrackGuard",
        "h_neg_only_native_safe_v6": "Hard negatives only",
        "csf50k_full40k": "CSF-50K",
        "self_training_rdd_v5": "Self-training",
        "real_only": "Real-only",
    }
    data["method_label"] = data["method"].map(labels)
    order = ["CF-CrackGuard", "Hard negatives only", "CSF-50K", "Self-training", "Real-only"]
    data.to_csv(SOURCE / "fig9_v6_rdd_runs.csv", index=False)
    rows = []
    for method in order:
        part = data[data["method_label"] == method]
        rows.append({
            "method_label": method,
            "fp_mean": part["mean_fp_regions_per_image"].mean(),
            "fp_p10": part["mean_fp_regions_per_image"].quantile(0.10),
            "fp_p90": part["mean_fp_regions_per_image"].quantile(0.90),
            "recall_mean": part["micro_box_recall"].mean(),
            "recall_p10": part["micro_box_recall"].quantile(0.10),
            "recall_p90": part["micro_box_recall"].quantile(0.90),
            "n_runs": len(part),
        })
    summary = pd.DataFrame(rows)
    summary.to_csv(SOURCE / "fig9_v6_rdd_summary.csv", index=False)
    fig = plt.figure(figsize=PHYSICAL_IN["fig9"])
    gs = fig.add_gridspec(2, 2, height_ratios=[1.08, 0.88], left=0.17, right=0.985, top=0.91, bottom=0.13, hspace=0.56, wspace=0.28)
    ax_fp = fig.add_subplot(gs[0, 0])
    ax_rec = fig.add_subplot(gs[0, 1], sharey=ax_fp)
    y = np.arange(len(order))[::-1]
    for yi, method in zip(y, order):
        part = data[data["method_label"] == method].sort_values(["source", "seed"])
        color = METHOD_COLORS[method]
        jitter = np.linspace(-0.16, 0.16, len(part))
        row = summary.set_index("method_label").loc[method]
        ax_fp.scatter(part["mean_fp_regions_per_image"], yi+jitter, s=15, color=color, alpha=0.42, edgecolor="white", linewidth=0.25)
        ax_fp.plot([row["fp_p10"], row["fp_p90"]], [yi, yi], color=color, lw=1.3)
        ax_fp.scatter(row["fp_mean"], yi, marker="D", s=34, color=color, edgecolor="white", linewidth=0.45, zorder=5)
        ax_rec.scatter(part["micro_box_recall"], yi+jitter, s=15, color=color, alpha=0.42, edgecolor="white", linewidth=0.25)
        ax_rec.plot([row["recall_p10"], row["recall_p90"]], [yi, yi], color=color, lw=1.3)
        ax_rec.scatter(row["recall_mean"], yi, marker="D", s=34, color=color, edgecolor="white", linewidth=0.45, zorder=5)
    ax_fp.set_yticks(y)
    ax_fp.set_yticklabels(order)
    ax_rec.tick_params(axis="y", left=False, labelleft=False)
    ax_fp.set_xlabel("FP regions per image")
    ax_rec.set_xlabel("Micro box recall")
    ax_fp.set_title("False-positive burden")
    ax_rec.set_title("Field detection recall")
    style_grid(ax_fp, "x")
    style_grid(ax_rec, "x")
    panel_letter(ax_fp, "a", x=-0.22)
    ax_p = fig.add_subplot(gs[1, :])
    for _, row in summary.iterrows():
        method = row["method_label"]
        color = METHOD_COLORS[method]
        ax_p.errorbar(row["fp_mean"], row["recall_mean"], xerr=[[row["fp_mean"]-row["fp_p10"]], [row["fp_p90"]-row["fp_mean"]]], yerr=[[row["recall_mean"]-row["recall_p10"]], [row["recall_p90"]-row["recall_mean"]]], fmt="D" if method == "CF-CrackGuard" else "o", ms=6.0, color=color, ecolor=color, elinewidth=1.0, capsize=2.4, mfc=color, mec="white", mew=0.6, label=method)
    ax_p.set_xlabel("FP regions per image (lower is better)")
    ax_p.set_ylabel("Micro box recall (higher is better)")
    ax_p.set_title("Mean field-domain operating points", pad=5)
    style_grid(ax_p, "both")
    ax_p.legend(loc="center left", bbox_to_anchor=(1.005, 0.5), fontsize=7.7)
    panel_letter(ax_p, "b", x=-0.09)
    export_figure(fig, "fig9")


def make_fig10() -> None:
    data = pd.read_csv(V6 / "mechanism_ablation" / "run_level_75.csv")
    variant_labels = {
        "h_neg_only": "H-neg (reference)",
        "h_pair_no_cf": "Paired H-neg",
        "h_pair_neg_cf": "+ CF consistency",
        "h_pair_neg_cf_fp": "+ FP-aware loss",
        "full_clean": "Full system",
    }
    data["variant_label"] = data["e3_variant"].map(variant_labels)
    metrics = ["dice", "cldice", "boundary_f1", "hard_bg_fp_rate"]
    cell = data.groupby(["e3_variant", "variant_label", "source", "target"], as_index=False)[metrics].mean()
    cell.to_csv(SOURCE / "fig10_v6_e3_cell_means.csv", index=False)
    ref = cell[cell["e3_variant"] == "h_neg_only"].set_index(["source", "target"])
    rows = []
    for variant in ["h_pair_no_cf", "h_pair_neg_cf", "h_pair_neg_cf_fp", "full_clean"]:
        part = cell[cell["e3_variant"] == variant].set_index(["source", "target"])
        for metric in metrics:
            effects = part[metric] - ref[metric]
            if metric == "hard_bg_fp_rate":
                effects = -effects
            for key, value in effects.items():
                rows.append({"variant": variant, "variant_label": variant_labels[variant], "source": key[0], "target": key[1], "metric": metric, "effect": value})
    effects = pd.DataFrame(rows)
    effects.to_csv(SOURCE / "fig10_v6_paired_effects.csv", index=False)
    macro = cell.groupby(["e3_variant", "variant_label"], as_index=False)[metrics].mean()
    macro.to_csv(SOURCE / "fig10_v6_macro.csv", index=False)
    fig = plt.figure(figsize=PHYSICAL_IN["fig10"])
    gs = fig.add_gridspec(1, 2, width_ratios=[1.65, 0.95], left=0.14, right=0.985, top=0.88, bottom=0.16, wspace=0.32)
    left = gs[0, 0].subgridspec(2, 2, hspace=0.62, wspace=0.42)
    panel_specs = [("dice", "Δ Dice", "a"), ("cldice", "Δ clDice", ""), ("boundary_f1", "Δ Boundary F1", ""), ("hard_bg_fp_rate", "Hard-FP reduction", "")]
    variant_order = ["full_clean", "h_pair_neg_cf_fp", "h_pair_neg_cf", "h_pair_no_cf"]
    colors = {"full_clean": PALETTE["guard"], "h_pair_neg_cf_fp": "#D1902F", "h_pair_neg_cf": "#7FA9B2", "h_pair_no_cf": "#B7A58B"}
    for idx, (metric, title, letter) in enumerate(panel_specs):
        ax = fig.add_subplot(left[idx // 2, idx % 2])
        for yi, variant in enumerate(variant_order):
            vals = effects[(effects["metric"] == metric) & (effects["variant"] == variant)]["effect"].to_numpy(float) * 100
            jitter = np.linspace(-0.13, 0.13, len(vals))
            ax.scatter(vals, yi+jitter, s=14, facecolor="white", edgecolor=colors[variant], linewidth=0.7, alpha=0.9)
            ax.scatter(vals.mean(), yi, marker="D", s=27, color=colors[variant], edgecolor="white", linewidth=0.45, zorder=5)
        ax.axvline(0, color=PALETTE["neutral_dark"], lw=0.72)
        ax.set_yticks(range(4))
        ax.set_yticklabels([variant_labels[v] for v in variant_order] if idx % 2 == 0 else [])
        ax.invert_yaxis()
        ax.set_title(title, pad=4)
        ax.set_xlabel("Percentage points")
        style_grid(ax, "x")
        if letter:
            panel_letter(ax, letter, x=-0.30)
    ax_r = fig.add_subplot(gs[0, 1])
    ref_macro = macro.set_index("e3_variant").loc["h_neg_only"]
    point_rows = []
    for variant in ["h_neg_only", "h_pair_no_cf", "h_pair_neg_cf", "h_pair_neg_cf_fp", "full_clean"]:
        row = macro.set_index("e3_variant").loc[variant]
        x = (row["dice"] - ref_macro["dice"]) * 100
        y = (ref_macro["hard_bg_fp_rate"] - row["hard_bg_fp_rate"]) * 100
        label = variant_labels[variant]
        color = "#66777F" if variant == "h_neg_only" else colors[variant]
        ax_r.scatter(x, y, marker="X" if variant == "h_neg_only" else "D", s=52, color=color, edgecolor="white", linewidth=0.6)
        point_rows.append((variant, x, y, color, label))
    label_offsets = {
        "h_neg_only": (5, 5),
        "h_pair_no_cf": (-5, -4),
        "h_pair_neg_cf": (-5, 5),
        "h_pair_neg_cf_fp": (-5, 7),
        "full_clean": (5, 2),
    }
    short_labels = {
        "h_neg_only": "H-neg",
        "h_pair_no_cf": "Paired H-neg",
        "h_pair_neg_cf": "CF consistency",
        "h_pair_neg_cf_fp": "FP-aware",
        "full_clean": "Full",
    }
    for variant, x, y, color, _ in point_rows:
        dx, dy = label_offsets[variant]
        ax_r.annotate(
            short_labels[variant],
            (x, y),
            xytext=(dx, dy),
            textcoords="offset points",
            ha="left" if dx >= 0 else "right",
            va="bottom" if dy >= 0 else "top",
            fontsize=7.2,
            color=color,
        )
    ax_r.axhline(0, color=PALETTE["neutral_mid"], lw=0.7, ls=(0, (2.5, 2.2)))
    ax_r.axvline(0, color=PALETTE["neutral_mid"], lw=0.7, ls=(0, (2.5, 2.2)))
    ax_r.set_xlabel("Δ Dice vs H-neg (pp)")
    ax_r.set_ylabel("Hard-FP reduction vs H-neg (pp)")
    ax_r.set_title("Macro Dice–FP trade-off", pad=5)
    style_grid(ax_r, "both")
    panel_letter(ax_r, "b", x=-0.22)
    export_figure(fig, "fig10")


def _binary_contour(mask: np.ndarray) -> np.ndarray:
    mask = mask.astype(bool)
    up = np.zeros_like(mask); up[1:] = mask[:-1]
    down = np.zeros_like(mask); down[:-1] = mask[1:]
    left = np.zeros_like(mask); left[:, 1:] = mask[:, :-1]
    right = np.zeros_like(mask); right[:, :-1] = mask[:, 1:]
    interior = mask & up & down & left & right
    return mask & ~interior


def _overlay_contour(rgb: np.ndarray, mask: np.ndarray, color=(229, 163, 46), width: int = 2) -> np.ndarray:
    contour = _binary_contour(mask)
    expanded = contour.copy()
    for _ in range(max(0, width - 1)):
        e = expanded.copy()
        e[1:] |= expanded[:-1]; e[:-1] |= expanded[1:]; e[:, 1:] |= expanded[:, :-1]; e[:, :-1] |= expanded[:, 1:]
        expanded = e
    out = rgb.copy()
    out[expanded] = np.array(color, dtype=np.uint8)
    return out


def _crop_local(rgb: np.ndarray, mask: np.ndarray, output_size: int = 512) -> np.ndarray:
    ys, xs = np.where(mask)
    if len(xs) == 0:
        return rgb
    cx = (xs.min() + xs.max()) / 2.0
    cy = (ys.min() + ys.max()) / 2.0
    side = max(xs.max() - xs.min() + 1, ys.max() - ys.min() + 1) * 3.1
    side = max(side, min(rgb.shape[:2]) * 0.28)
    x0 = int(round(cx - side / 2)); y0 = int(round(cy - side / 2))
    x1 = int(round(cx + side / 2)); y1 = int(round(cy + side / 2))
    x0 = max(0, x0); y0 = max(0, y0); x1 = min(rgb.shape[1], x1); y1 = min(rgb.shape[0], y1)
    crop = Image.fromarray(rgb[y0:y1, x0:x1]).resize((output_size, output_size), Image.Resampling.LANCZOS)
    return np.asarray(crop)


def make_fig12() -> None:
    selection = pd.read_csv(V6 / "07_figure_selection" / "final_visual_selection.csv")
    desired = [
        "cfd_to_s2ds_crack/train/000003",
        "crack500_to_crackls315/train/000009",
        "crackls315_to_cfd/train/000135",
        "cracktree260_to_crack500/train/000476",
        "s2ds_crack_to_cracktree260/train/000006",
        "crackls315_to_rdd2022_field/train/000226",
        "cfd_to_rdd2022_field/train/000098",
    ]
    selection = selection.set_index("sample_id").loc[desired].reset_index()
    selection.to_csv(SOURCE / "fig12_v6_selection.csv", index=False)
    asset_root = V6 / "07_figure_selection" / "final_visual_assets"
    route_labels = {
        "cfd_to_s2ds_crack": "CFD →\nS2DS-crack",
        "crack500_to_crackls315": "CRACK500 →\nCrackLS315",
        "crackls315_to_cfd": "CrackLS315 → CFD",
        "cracktree260_to_crack500": "CrackTree260 →\nCRACK500",
        "s2ds_crack_to_cracktree260": "S2DS-crack →\nCrackTree260",
        "crackls315_to_rdd2022_field": "CrackLS315 →\nRDD2022",
        "cfd_to_rdd2022_field": "CFD → RDD2022",
    }
    fig = plt.figure(figsize=PHYSICAL_IN["fig12"])
    gs = fig.add_gridspec(7, 7, width_ratios=[1.48, 1, 1, 1, 1, 1, 1], left=0.025, right=0.992, top=0.945, bottom=0.090, wspace=0.035, hspace=0.085)
    titles = ["I₀ target\nbackground", "Surface / valid /\nnative-ignore", "I⁺ injected", "Injected-mask\ncontour", "|I⁺ − I₀|\nresidual", "Local detail"]
    for ci, title in enumerate(titles, start=1):
        ax_title = fig.add_subplot(gs[0, ci])
        ax_title.set_title(title, fontsize=8.6, fontweight="bold", pad=8)
        ax_title.axis("off")
    residual_max = 192.0
    residual_cmap = LinearSegmentedColormap.from_list("residual", ["#FFFFFF", "#D9EEF1", "#70AFBA", PALETTE["guard_dark"]])
    last_residual = None
    for ri, row in selection.iterrows():
        route = row["sample_id"].split("/train/")[0]
        index = row["sample_id"].split("/")[-1]
        prefix = f"{route}_train_{index}"
        folder = asset_root / route
        i0 = np.asarray(Image.open(folder / f"{prefix}__i0.png").convert("RGB"))
        ip = np.asarray(Image.open(folder / f"{prefix}__i_plus.png").convert("RGB"))
        mask = np.asarray(Image.open(folder / f"{prefix}__injected_mask.png").convert("L")) > 0
        support = np.asarray(Image.open(folder / f"{prefix}__support.png").convert("L")) > 0
        surface = np.asarray(Image.open(folder / f"{prefix}__surface.png").convert("L")) > 0
        valid = np.asarray(Image.open(folder / f"{prefix}__valid.png").convert("L")) > 0
        ignore = np.asarray(Image.open(folder / f"{prefix}__ignore.png").convert("L")) > 0
        map_rgb = np.full((*surface.shape, 3), 246, dtype=np.uint8)
        map_rgb[surface] = np.array([215, 232, 235], dtype=np.uint8)
        map_rgb[valid] = np.array([91, 161, 173], dtype=np.uint8)
        map_rgb[ignore] = np.array([214, 127, 76], dtype=np.uint8)
        map_rgb = _overlay_contour(map_rgb, support, color=(229, 163, 46), width=2)
        ip_contour = _overlay_contour(ip, mask, color=(229, 163, 46), width=2)
        y0 = 0.299 * i0[:, :, 0] + 0.587 * i0[:, :, 1] + 0.114 * i0[:, :, 2]
        yp = 0.299 * ip[:, :, 0] + 0.587 * ip[:, :, 1] + 0.114 * ip[:, :, 2]
        residual = np.abs(yp - y0)
        local = _crop_local(ip_contour, mask)
        ax_label = fig.add_subplot(gs[ri, 0]); ax_label.axis("off")
        role = "field background" if "rdd2022" in route else "benchmark route"
        ax_label.text(0.02, 0.60, route_labels[route], ha="left", va="center", fontsize=9.0, fontweight="bold", linespacing=1.05)
        ax_label.text(0.02, 0.23, f"{index}  ·  {role}", ha="left", va="center", fontsize=7.5, color=PALETTE["neutral_mid"])
        panels = [i0, map_rgb, ip, ip_contour, residual, local]
        for ci, panel in enumerate(panels, start=1):
            ax = fig.add_subplot(gs[ri, ci])
            if ci == 5:
                last_residual = ax.imshow(panel, cmap=residual_cmap, vmin=0, vmax=residual_max)
            else:
                ax.imshow(panel)
            ax.set_xticks([]); ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(True); spine.set_color("#C6D0D4"); spine.set_linewidth(0.45)
    legend_handles = [
        Patch(facecolor="#D7E8EB", edgecolor="none", label="surface"),
        Patch(facecolor="#5BA1AD", edgecolor="none", label="teacher-valid"),
        Patch(facecolor="#D67F4C", edgecolor="none", label="native-ignore"),
        Patch(facecolor="#E5A32E", edgecolor="none", label="injection support / contour"),
    ]
    fig.legend(handles=legend_handles, loc="lower left", bbox_to_anchor=(0.205, 0.014), ncol=4, frameon=False, fontsize=7.6, handlelength=1.3, columnspacing=1.0)
    cax = fig.add_axes([0.735, 0.043, 0.225, 0.012])
    cb = fig.colorbar(last_residual, cax=cax, orientation="horizontal")
    cb.set_ticks([0, 96, 192]); cb.ax.tick_params(labelsize=7.2, length=2, pad=1)
    cb.set_label("Absolute luminance change", fontsize=7.7, labelpad=1.5)
    cb.ax.xaxis.set_label_position("top")
    export_figure(fig, "fig12")


def write_action_list() -> None:
    lines = [
        "# V6 论文图片更新与选图清单",
        "",
        "## 不需要重新训练",
        "",
        "V6 结果包已包含受配对协议影响的正式重训和 E2 复评，无需追加训练。本次仅重新汇总、绘图，并完成 Fig. 11 后两列共 16 次最小推理重渲染。",
        "",
        "## 直接保留",
        "",
        "- Fig. 3：数据划分与 5×5 协议图原样保留，并在交付目录中附带未改动副本。",
        "- Fig. 11：8 个锁定真实 test 样例以及输入/GT、CSF-50K、self-training 三列保持不变。",
        "",
        "## 本次已完成",
        "",
        "- Fig. 1：V6 跨域 Dice–hard-FP 总览。",
        "- Fig. 2（Visio）：保留原结构，删除 blanket `crack-free I0`；加入 teacher TTA、native-crack ignore、surface ROI、valid background 与 masked losses；原始 `fig2.vsdx` 未覆盖。",
        "- Fig. 4：八方法跨域 Dice、clDice、Pixel AP 与 hard-FP 柱图。",
        "- Fig. 5：V6 Ours−CSF-50K 的 5×5 差值热图。",
        "- Fig. 6：按目标域分层的配对效应。",
        "- Fig. 7：V6 E2 独立 FROC。",
        "- Fig. 8：V6 配对效应、胜出 cell 数与 FP≤0.010 结果。",
        "- Fig. 9：V6 RDD run-level 分布与均值 Pareto；旧审计修正面板删除。",
        "- Fig. 10：V6 E3 机制隔离；结论改为 pairing 独立增益较弱。",
        "- Fig. 11：仅用 V6 `h_neg_only` seed1 和 V6 formal-main seed1 重渲染后两列，并重算每格 FP 与 Det/GT；共 8×2=16 次推理。",
        "- Fig. 12：7 个通过硬 QC 的 V6 pair 全量重建。",
        "",
        "## Fig. 12 最终样例顺序",
        "",
        "1. `cfd_to_s2ds_crack/train/000003`",
        "2. `crack500_to_crackls315/train/000009`",
        "3. `crackls315_to_cfd/train/000135`",
        "4. `cracktree260_to_crack500/train/000476`",
        "5. `s2ds_crack_to_cracktree260/train/000006`",
        "6. `crackls315_to_rdd2022_field/train/000226`",
        "7. `cfd_to_rdd2022_field/train/000098`",
    ]
    (OUT / "FIGURE_UPDATE_AND_SELECTION_CHECKLIST_CN.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_qa() -> None:
    retained = {f"fig{number}" for number in range(4, 11)}
    expected = {
        stem: [round(w * PNG_DPI), round(h * PNG_DPI)]
        for stem, (w, h) in PHYSICAL_IN.items()
        if stem in retained
    }
    checks = {}
    for stem, size in expected.items():
        png = MAIN / f"{stem}.png"
        with Image.open(png) as image:
            checks[stem] = {
                "png_size": list(image.size),
                "expected_png_size": size,
                "size_pass": list(image.size) == size,
                "sha256": sha256(png),
                "exports_present": all((MAIN / f"{stem}.{ext}").exists() for ext in ("png", "svg", "pdf", "tiff")),
            }
    report = {
        "backend": "Python/Matplotlib only",
        "font": "Times New Roman",
        "source_package": str(V6),
        "training_rerun": False,
        "figures": checks,
        "all_pass": all(v["size_pass"] and v["exports_present"] for v in checks.values()),
    }
    (QA / "v6_figure_qa.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def main() -> None:
    setup_style()
    ensure_dirs()
    runs = read_run_data()
    cells = cell_means(runs)
    macro = macro_table(cells)
    runs.to_csv(SOURCE / "v6_combined_run_data.csv", index=False)
    cells.to_csv(SOURCE / "v6_cell_means.csv", index=False)
    macro.to_csv(SOURCE / "v6_macro_8methods.csv", index=False)
    make_fig4(macro)
    make_fig5(cells)
    make_fig6(cells)
    make_fig7()
    make_fig8(cells, macro)
    make_fig9()
    make_fig10()
    write_qa()
    print(f"Wrote final Fig. 4--10 assets to {MAIN}")


if __name__ == "__main__":
    main()
