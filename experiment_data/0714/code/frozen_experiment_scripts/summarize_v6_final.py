#!/usr/bin/env python3
"""Create compact, claim-bounded summaries for the V6 validity correction."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


METRICS = ["dice", "cldice", "boundary_f1", "fp_rate", "pixel_ap"]
E2_METRICS = [
    "mean_dice",
    "mean_gt_component_recall",
    "mean_pixel_fpr",
    "mean_fp_regions_per_image",
]


def read(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(path)
    return pd.read_csv(path)


def write(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False, encoding="utf-8-sig")


def cell_means(frame: pd.DataFrame, metrics: list[str]) -> pd.DataFrame:
    return frame.groupby(["source", "target"], as_index=False)[metrics].mean()


def compare_cells(ours: pd.DataFrame, other: pd.DataFrame, other_name: str) -> pd.DataFrame:
    metrics = [metric for metric in METRICS if metric in ours and metric in other]
    left = cell_means(ours, metrics)
    right = cell_means(other, metrics)
    merged = left.merge(right, on=["source", "target"], suffixes=("_ours", "_other"), validate="one_to_one")
    merged = merged[merged["source"] != merged["target"]]
    rows: list[dict[str, object]] = []
    for metric in metrics:
        delta = merged[f"{metric}_ours"] - merged[f"{metric}_other"]
        higher = metric != "fp_rate"
        wins = int((delta > 0).sum()) if higher else int((delta < 0).sum())
        rows.append(
            {
                "comparison": f"V6 vs {other_name}",
                "scope": "cross_domain_20_cells",
                "metric": metric,
                "ours_mean": merged[f"{metric}_ours"].mean(),
                "other_mean": merged[f"{metric}_other"].mean(),
                "raw_delta_ours_minus_other": delta.mean(),
                "ours_win_cells": wins,
                "cells": len(merged),
            }
        )
    return pd.DataFrame(rows)


def froc_grid(
    frame: pd.DataFrame,
    method: str,
    display_name: str,
    expected_cells: int,
) -> pd.DataFrame:
    subset = frame[
        (frame["method"] == method)
        & (frame["min_region_area"] == 16)
        & (frame["source"] != frame["target"])
        & (frame["is_froc_grid"] == True)  # noqa: E712
    ].copy()
    subset = subset.drop_duplicates(["source", "target", "seed", "threshold"])
    expected = expected_cells * 3 * 9
    if len(subset) != expected:
        raise RuntimeError(f"{display_name}: expected {expected} FROC rows, found {len(subset)}")
    result = subset.groupby("threshold", as_index=False)[E2_METRICS].mean()
    result.insert(0, "method", display_name)
    result.insert(1, "scope", f"cross_domain_{expected_cells}_cells_x3seeds")
    result.insert(2, "min_region_area", 16)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--v6-root", type=Path, required=True)
    parser.add_argument("--old-root", type=Path, required=True)
    parser.add_argument("--baseline-e2", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    v6 = args.v6_root.resolve()
    old = args.old_root.resolve()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)

    ours = read(v6 / "formal_main_rdd/summaries/main_ours_all_75_rows.csv")
    if len(ours) != 75:
        raise RuntimeError(f"Expected 75 V6 main rows, found {len(ours)}")

    baseline_stats = read(old / "05_v4_reference/v4_paper_main_mean_std.csv")
    csf_stats = baseline_stats[baseline_stats["method"] == "csf50k_full40k"].copy()
    csf = csf_stats[["source", "target"] + [f"{metric}_mean" for metric in METRICS]].rename(
        columns={f"{metric}_mean": metric for metric in METRICS}
    )
    st = read(old / "02_self_training_full_matrix/e4b_self_training_full_matrix_all_rows.csv")
    core = pd.concat(
        [compare_cells(ours, csf, "CSF-50K"), compare_cells(ours, st, "self-training")],
        ignore_index=True,
    )
    write(core, output / "core_cross_domain_comparison.csv")

    rdd_ours = read(v6 / "formal_main_rdd/summaries/rdd_ours_primary_15_rows.csv")
    rdd_hneg = read(v6 / "formal_extras/summaries/rdd_hneg_primary_15_rows.csv")
    rdd_old = read(old / "01_rdd_field/rdd_v4_v5_all_rows.csv")
    rdd_old = rdd_old[
        rdd_old["method"].isin({"real_only", "csf50k_full40k", "self_training_rdd_v5"})
        & (rdd_old["threshold_mode"] == "source_val")
        & (rdd_old["min_area"] == 25)
    ].copy()
    rdd_ours["method"] = "cf_crackguard_native_safe_v6"
    rdd_hneg["method"] = "h_neg_only_native_safe_v6"
    rdd = pd.concat([rdd_old, rdd_ours, rdd_hneg], ignore_index=True, sort=False)
    rdd_macro = (
        rdd.groupby("method", as_index=False)[["mean_fp_regions_per_image", "micro_box_recall"]]
        .agg(["mean", "std", "count"])
        .reset_index()
    )
    rdd_macro.columns = ["_".join(column).strip("_") if isinstance(column, tuple) else column for column in rdd_macro.columns]
    write(rdd_macro, output / "rdd_primary_macro.csv")

    affected = read(v6 / "formal_e2/summaries/affected_e2_froc_grid.csv")
    baseline_e2 = read(args.baseline_e2.resolve())
    st_e2 = read(old / "04_e2_independent/e2_extensions_all_rows.csv")
    froc = pd.concat(
        [
            froc_grid(affected, "main", "cf_crackguard_native_safe_v6", 20),
            froc_grid(affected, "e3_h_neg_only", "h_neg_only_native_safe_v6", 5),
            froc_grid(affected, "ours_st", "ours_plus_st_native_safe_v6", 5),
            froc_grid(baseline_e2, "csf50k_full40k", "csf50k_full40k", 20),
            froc_grid(st_e2, "self_training_full_v5", "self_training_full_v5", 20),
        ],
        ignore_index=True,
    )
    write(froc, output / "e2_froc_macro_common_threshold.csv")

    e3 = read(v6 / "formal_extras/summaries/e3_variant_summary.csv")
    write(e3, output / "e3_variant_summary.csv")

    core_index = core.set_index(["comparison", "metric"])
    v_csf_dice = core_index.loc[("V6 vs CSF-50K", "dice")]
    v_csf_topo = core_index.loc[("V6 vs CSF-50K", "cldice")]
    v_st_dice = core_index.loc[("V6 vs self-training", "dice")]
    v_st_fp = core_index.loc[("V6 vs self-training", "fp_rate")]
    rdd_idx = rdd_macro.set_index("method")
    ours_rdd = rdd_idx.loc["cf_crackguard_native_safe_v6"]
    csf_rdd = rdd_idx.loc["csf50k_full40k"]
    st_rdd = rdd_idx.loc["self_training_rdd_v5"]

    report = f"""# V6 最终结果解释

## 结论

旧反事实配对生成器的几何与监督假设不成立，因此不能只修改旧 Fig. 12。V6 仅替换受该生成器影响的 Ours 分支，六个 baseline、self-training、数据划分、真实测试标签和阈值协议保持不变。

## 主要数字

- 跨域 20 cells：V6 相对 CSF-50K 的 Dice 平均差为 {v_csf_dice['raw_delta_ours_minus_other']:+.6f}，胜 {int(v_csf_dice['ours_win_cells'])}/20；clDice 平均差为 {v_csf_topo['raw_delta_ours_minus_other']:+.6f}，胜 {int(v_csf_topo['ours_win_cells'])}/20。
- 相对 self-training：Dice 平均差为 {v_st_dice['raw_delta_ours_minus_other']:+.6f}，胜 {int(v_st_dice['ours_win_cells'])}/20；fp_rate 平均差为 {v_st_fp['raw_delta_ours_minus_other']:+.6f}，低 FP 胜 {int(v_st_fp['ours_win_cells'])}/20。不能宣称所有指标全面领先 self-training。
- RDD：V6 Ours 的 FP regions/image 为 {ours_rdd['mean_fp_regions_per_image_mean']:.6f}，box recall 为 {ours_rdd['micro_box_recall_mean']:.6f}；CSF-50K 为 {csf_rdd['mean_fp_regions_per_image_mean']:.6f}/{csf_rdd['micro_box_recall_mean']:.6f}，self-training 为 {st_rdd['mean_fp_regions_per_image_mean']:.6f}/{st_rdd['micro_box_recall_mean']:.6f}。V6 Ours 在 RDD 上同时优于这两个强对手的 FP 与召回。
- E3：Full 相对 h-neg-only 的优势较小；部分配对变体在个别精度指标上更高。因此“反事实配对本身带来稳定独立增益”不能作为主结论，建议把核心叙事降为 valid-background hard-negative synthesis + FP-aware learning。
- Ours+ST 在 5-cell pilot 上表现出互补性，但它仍是 pilot，不应写成完整 5x5 主结论。

## 可发表的诚实表述

V6 的可靠优势集中在：相对同类合成数据基线 CSF-50K 的跨域拓扑/边界质量、更低的像素误报，以及 RDD 现场域上的 FP-recall Pareto 改善。它不是 25 cells、所有指标都全面领先的模型；最终论文应以 FP-budget、FROC、clDice/Boundary-F1 和 RDD 为主证据。
"""
    (output / "RESULT_INTERPRETATION_CN.md").write_text(report, encoding="utf-8-sig")


if __name__ == "__main__":
    main()
