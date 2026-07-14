#!/usr/bin/env python3
"""Build the compact, audit-checked V6 result handoff.

Only unaffected V4/V5 baselines and self-training artifacts are reused. Every
result derived from the superseded counterfactual-pair generator is replaced by
the corresponding V6 artifact before any combined table is written.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import pandas as pd


OLD_OURS_METHOD = "cf_crackguard_source_isolated_v4"
SUPERSEDED_OURS_METHODS = {
    OLD_OURS_METHOD,
    "cf_crackguard_rdd_adapted_v4",
}
NEW_OURS_METHOD = "cf_crackguard_native_safe_v6"
BASELINE_METHODS = {
    "real_only",
    "real_aug",
    "csf50k_full40k",
    "copypaste_random4k",
    "copypaste_hard4k",
    "crackgen_rrt_controlnet",
}
HIGHER_IS_BETTER = {
    "dice",
    "iou",
    "precision",
    "recall",
    "cldice",
    "boundary_f1",
    "pixel_ap",
    "dice_at_fp_010",
    "cldice_at_fp_010",
    "micro_box_recall",
}


def require(path: Path) -> Path:
    if not path.exists():
        raise FileNotFoundError(path)
    return path


def read_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(require(path))


def write_csv(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False, encoding="utf-8-sig")


def copy_if_present(source: Path, destination: Path) -> None:
    if source.exists():
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)


def verify_three_seed_matrix(frame: pd.DataFrame, expected_cells: int, label: str) -> None:
    required = {"source", "target", "seed"}
    if not required.issubset(frame.columns):
        raise RuntimeError(f"{label}: missing columns {sorted(required - set(frame.columns))}")
    cells = frame.groupby(["source", "target"])["seed"].nunique()
    if len(cells) != expected_cells or not (cells == 3).all():
        raise RuntimeError(
            f"{label}: expected {expected_cells} cells x 3 seeds, got "
            f"{len(cells)} cells and seed counts {cells.value_counts().to_dict()}"
        )


def mean_std_table(frame: pd.DataFrame, metrics: list[str], method: str) -> pd.DataFrame:
    stats = frame.groupby(["source", "target"])[metrics].agg(["mean", "std", "count"])
    stats.columns = ["_".join(column) for column in stats.columns.to_flat_index()]
    result = stats.reset_index()
    result.insert(2, "method", method)
    return result


def paired_table(ours: pd.DataFrame, other: pd.DataFrame, other_name: str, metrics: list[str]) -> pd.DataFrame:
    left = ours[["source", "target"] + [f"{metric}_mean" for metric in metrics]].copy()
    right = other[["source", "target"] + [f"{metric}_mean" for metric in metrics]].copy()
    merged = left.merge(right, on=["source", "target"], suffixes=("_ours", "_other"), validate="one_to_one")
    merged.insert(2, "other_method", other_name)
    for metric in metrics:
        ours_col = f"{metric}_mean_ours"
        other_col = f"{metric}_mean_other"
        merged[f"{metric}_raw_delta"] = merged[ours_col] - merged[other_col]
        if metric in HIGHER_IS_BETTER:
            merged[f"{metric}_improvement"] = merged[f"{metric}_raw_delta"]
        else:
            merged[f"{metric}_improvement"] = -merged[f"{metric}_raw_delta"]
        merged[f"{metric}_ours_better"] = merged[f"{metric}_improvement"] > 0
    return merged


def paired_summary(paired: pd.DataFrame, metrics: list[str]) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for scope, scoped in {
        "all_25_cells": paired,
        "cross_domain_20_cells": paired[paired["source"] != paired["target"]],
        "in_domain_5_cells": paired[paired["source"] == paired["target"]],
    }.items():
        for metric in metrics:
            rows.append(
                {
                    "scope": scope,
                    "metric": metric,
                    "cells": len(scoped),
                    "ours_mean": scoped[f"{metric}_mean_ours"].mean(),
                    "other_mean": scoped[f"{metric}_mean_other"].mean(),
                    "raw_delta_ours_minus_other": scoped[f"{metric}_raw_delta"].mean(),
                    "improvement_direction_adjusted": scoped[f"{metric}_improvement"].mean(),
                    "ours_win_cells": int(scoped[f"{metric}_ours_better"].sum()),
                }
            )
    return pd.DataFrame(rows)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def build(args: argparse.Namespace) -> Path:
    v6 = args.v6_root.resolve()
    old = args.old_root.resolve()
    e2_baseline = args.e2_baseline_csv.resolve()
    code_root = args.code_root.resolve()
    docs_root = args.docs_root.resolve()
    output = args.output.resolve()
    stage = output.parent / f".{output.name}.staging"

    if output.exists() and not args.replace:
        raise FileExistsError(f"Output exists; pass --replace to replace it: {output}")
    if stage.exists():
        shutil.rmtree(stage)
    stage.mkdir(parents=True)

    main_root = require(v6 / "formal_main_rdd")
    extras_root = require(v6 / "formal_extras")
    e2_root = require(v6 / "formal_e2")
    for marker in [main_root / "all_done.json", extras_root / "all_done.json", e2_root / "all_done.json"]:
        require(marker)

    main = read_csv(main_root / "summaries/main_ours_all_75_rows.csv")
    if len(main) != 75:
        raise RuntimeError(f"V6 main matrix must contain 75 rows, found {len(main)}")
    verify_three_seed_matrix(main, 25, "V6 main matrix")
    main["method"] = NEW_OURS_METHOD

    baseline_stats = read_csv(old / "05_v4_reference/v4_paper_main_mean_std.csv")
    baseline_stats = baseline_stats[baseline_stats["method"].isin(BASELINE_METHODS)].copy()
    if len(baseline_stats) != 150 or set(baseline_stats["method"]) != BASELINE_METHODS:
        raise RuntimeError("Unaffected baseline table is not exactly six methods x 25 cells")

    common_main_metrics = [
        metric
        for metric in ["dice", "iou", "precision", "recall", "cldice", "boundary_f1", "fp_rate", "pixel_ap"]
        if metric in main.columns and f"{metric}_mean" in baseline_stats.columns
    ]
    ours_stats = mean_std_table(main, common_main_metrics, NEW_OURS_METHOD)
    paper_columns = list(baseline_stats.columns)
    for column in paper_columns:
        if column not in ours_stats:
            ours_stats[column] = pd.NA
    ours_stats = ours_stats[paper_columns]
    paper_main = pd.concat([baseline_stats, ours_stats], ignore_index=True)

    write_csv(main, stage / "01_main_matrix/main_ours_all_75_rows.csv")
    write_csv(ours_stats, stage / "01_main_matrix/main_ours_25cell_mean_std.csv")
    write_csv(baseline_stats, stage / "01_main_matrix/unaffected_six_baselines_25cell_mean_std.csv")
    write_csv(paper_main, stage / "01_main_matrix/paper_main_7methods_25cell_mean_std.csv")

    csf = baseline_stats[baseline_stats["method"] == "csf50k_full40k"]
    paired_metrics = [metric for metric in common_main_metrics if metric in {"dice", "cldice", "boundary_f1", "fp_rate"}]
    paired_csf = paired_table(ours_stats, csf, "csf50k_full40k", paired_metrics)
    write_csv(paired_csf, stage / "01_main_matrix/ours_vs_csf_25cells.csv")
    write_csv(paired_summary(paired_csf, paired_metrics), stage / "01_main_matrix/ours_vs_csf_summary.csv")

    all_paired = []
    for method, frame in baseline_stats.groupby("method"):
        all_paired.append(paired_table(ours_stats, frame, method, paired_metrics))
    write_csv(pd.concat(all_paired, ignore_index=True), stage / "01_main_matrix/ours_vs_each_baseline_25cells.csv")

    st_rows = read_csv(old / "02_self_training_full_matrix/e4b_self_training_full_matrix_all_rows.csv")
    verify_three_seed_matrix(st_rows, 25, "self-training matrix")
    st_rows["method"] = "self_training_uda"
    st_metrics = [
        metric
        for metric in ["dice", "cldice", "boundary_f1", "fp_rate", "hard_bg_fp_rate", "dice_at_fp_010", "cldice_at_fp_010"]
        if metric in st_rows.columns and metric in main.columns
    ]
    st_stats = mean_std_table(st_rows, st_metrics, "self_training_uda")
    ours_st_stats = mean_std_table(main, st_metrics, NEW_OURS_METHOD)
    paired_st = paired_table(ours_st_stats, st_stats, "self_training_uda", st_metrics)
    write_csv(st_rows, stage / "02_self_training_unaffected/self_training_all_75_rows.csv")
    write_csv(st_stats, stage / "02_self_training_unaffected/self_training_25cell_mean_std.csv")
    write_csv(paired_st, stage / "02_self_training_unaffected/ours_vs_self_training_25cells.csv")
    write_csv(paired_summary(paired_st, st_metrics), stage / "02_self_training_unaffected/ours_vs_self_training_summary.csv")

    rdd_ours = read_csv(main_root / "summaries/rdd_ours_primary_15_rows.csv")
    rdd_hneg = read_csv(extras_root / "summaries/rdd_hneg_primary_15_rows.csv")
    if len(rdd_ours) != 15 or len(rdd_hneg) != 15:
        raise RuntimeError("RDD V6 summaries must each contain 15 primary rows")
    rdd_old = read_csv(old / "01_rdd_field/rdd_v4_v5_all_rows.csv")
    rdd_unaffected = rdd_old[
        rdd_old["method"].isin({"real_only", "csf50k_full40k", "self_training_rdd_v5"})
        & (rdd_old["threshold_mode"] == "source_val")
        & (rdd_old["min_area"] == 25)
    ].copy()
    if len(rdd_unaffected) != 45:
        raise RuntimeError(f"Expected 45 unaffected RDD primary rows, found {len(rdd_unaffected)}")
    rdd_ours["method"] = NEW_OURS_METHOD
    rdd_hneg["method"] = "h_neg_only_native_safe_v6"
    rdd_primary = pd.concat([rdd_unaffected, rdd_ours, rdd_hneg], ignore_index=True, sort=False)
    rdd_macro = (
        rdd_primary.groupby("method")[["mean_fp_regions_per_image", "micro_box_recall"]]
        .agg(["mean", "std", "count"])
        .reset_index()
    )
    rdd_macro.columns = ["_".join(column).strip("_") if isinstance(column, tuple) else column for column in rdd_macro.columns]
    write_csv(rdd_ours, stage / "03_rdd_field/rdd_ours_primary_15_rows.csv")
    write_csv(rdd_hneg, stage / "03_rdd_field/rdd_hneg_primary_15_rows.csv")
    write_csv(rdd_unaffected, stage / "03_rdd_field/rdd_unaffected_primary_45_rows.csv")
    write_csv(rdd_primary, stage / "03_rdd_field/rdd_primary_all_methods.csv")
    write_csv(rdd_macro, stage / "03_rdd_field/rdd_method_macro.csv")

    rdd_audit_files = 0
    for audit_root, label in [
        (main_root / "metrics/rdd_ours", "ours"),
        (extras_root / "metrics/rdd_hneg", "h_neg_only"),
    ]:
        if not audit_root.exists():
            continue
        for source in sorted(audit_root.rglob("rdd_audit_regions_first100.csv")):
            relative = source.relative_to(audit_root)
            destination = stage / "03_rdd_field/audit_candidates_v6" / label / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, destination)
            rdd_audit_files += 1

    e3_rows = read_csv(extras_root / "summaries/e3_all_75_rows.csv")
    e6_rows = read_csv(extras_root / "summaries/e6_ours_5_rows.csv")
    ours_st_rows = read_csv(extras_root / "summaries/ours_st_15_rows.csv")
    if len(e3_rows) != 75 or len(e6_rows) != 5 or len(ours_st_rows) != 15:
        raise RuntimeError(
            f"Extension row counts are incomplete: E3={len(e3_rows)}, E6={len(e6_rows)}, "
            f"Ours+ST={len(ours_st_rows)}"
        )
    for name in ["e3_all_75_rows.csv", "e3_variant_summary.csv", "e6_ours_5_rows.csv", "ours_st_15_rows.csv"]:
        copy_if_present(extras_root / "summaries" / name, stage / "04_ablations_and_extensions" / name)

    affected_e2 = read_csv(e2_root / "summaries/affected_e2_all_rows.csv")
    if not {"min_region_area", "method"}.issubset(affected_e2.columns):
        raise RuntimeError("Affected E2 table is missing protocol columns")
    if "artifact_path" not in affected_e2 or affected_e2["artifact_path"].nunique() != 165:
        raise RuntimeError(
            "Affected E2 table must contain exactly 165 unique job artifacts; found "
            f"{affected_e2['artifact_path'].nunique() if 'artifact_path' in affected_e2 else 'missing column'}"
        )
    baseline_e2 = read_csv(e2_baseline)
    baseline_e2 = baseline_e2[baseline_e2["method"].isin(BASELINE_METHODS)].copy()
    st_e2 = read_csv(old / "04_e2_independent/e2_extensions_all_rows.csv")
    st_e2 = st_e2[st_e2["method"].astype(str).str.startswith("self_training")].copy()
    baseline_e2 = baseline_e2[baseline_e2["min_region_area"] == 16]
    st_e2 = st_e2[st_e2["min_region_area"] == 16]
    affected_e2_16 = affected_e2[affected_e2["min_region_area"] == 16].copy()
    combined_e2 = pd.concat([baseline_e2, st_e2, affected_e2_16], ignore_index=True, sort=False)
    write_csv(affected_e2, stage / "05_e2_independent/affected_e2_all_rows.csv")
    write_csv(affected_e2_16, stage / "05_e2_independent/affected_e2_minarea16.csv")
    write_csv(baseline_e2, stage / "05_e2_independent/unaffected_six_baselines_minarea16.csv")
    write_csv(st_e2, stage / "05_e2_independent/unaffected_self_training_minarea16.csv")
    write_csv(combined_e2, stage / "05_e2_independent/combined_e2_minarea16.csv")
    for name in ["affected_e2_source_val_operating_points.csv", "affected_e2_froc_grid.csv", "verification.json"]:
        copy_if_present(e2_root / "summaries" / name, stage / "05_e2_independent" / name)

    pair_qc = read_csv(main_root / "summaries/pair_qc_all_30_routes.csv")
    if len(pair_qc) != 30:
        raise RuntimeError(f"Expected 30 pair-QC routes, found {len(pair_qc)}")
    qc_checks = {
        "status": bool((pair_qc["status"] == "passed").all()),
        "target_labels_used": bool((pair_qc["target_labels_used"] == False).all()),  # noqa: E712
        "support_surface": bool((pair_qc["min_support_surface_overlap"] == 1.0).all()),
        "support_valid": bool((pair_qc["min_support_valid_overlap"] == 1.0).all()),
        "support_ignore": bool((pair_qc["max_support_ignore_overlap"] == 0.0).all()),
    }
    if not all(qc_checks.values()):
        raise RuntimeError(f"Pair-QC gate failed: {qc_checks}")
    write_csv(pair_qc, stage / "06_pair_validity/pair_qc_all_30_routes.csv")
    for root, label in [(main_root, "formal_main_rdd"), (extras_root, "formal_extras"), (e2_root, "formal_e2")]:
        copy_if_present(root / "all_done.json", stage / "00_overview" / f"{label}_all_done.json")
        copy_if_present(root / "runs/dry_run_summary.json", stage / "00_overview" / f"{label}_dry_run_summary.json")
        copy_if_present(root / "runs/state.jsonl", stage / "00_overview" / f"{label}_state.jsonl")
    for name in [
        "all_done.json",
        "benchmark_gate_all_rows.csv",
        "benchmark_gate_method_mean.csv",
        "rdd_gate_all_rows.csv",
        "rdd_gate_method_mean.csv",
        "pair_qc_summary.csv",
    ]:
        source = v6 / "pilot" / name
        destination = stage / "00_overview/pilot_gate" / name
        if not source.exists():
            continue
        if name == "benchmark_gate_all_rows.csv":
            pilot = read_csv(source)
            pilot = pilot[~pilot["method"].isin(SUPERSEDED_OURS_METHODS)].copy()
            write_csv(pilot, destination)
        elif name in {"benchmark_gate_method_mean.csv", "rdd_gate_method_mean.csv"}:
            pilot = read_csv(source)
            if "comparison_label" in pilot:
                pilot = pilot[pilot["comparison_label"] != "legacy_v4"].copy()
            write_csv(pilot, destination)
        elif name == "rdd_gate_all_rows.csv":
            pilot = read_csv(source)
            if "method" in pilot:
                pilot = pilot[~pilot["method"].isin(SUPERSEDED_OURS_METHODS)].copy()
            if "comparison_label" in pilot:
                pilot = pilot[pilot["comparison_label"] != "legacy_v4"].copy()
            write_csv(pilot, destination)
        else:
            copy_if_present(source, destination)

    if (v6 / "figure_selection").exists():
        figure_source = v6 / "figure_selection"
        figure_destination = stage / "07_figure_selection"
        for name in [
            "top10_candidates_per_route.csv",
            "selected_pairs.csv",
            "selection_protocol.json",
            "final_visual_selection.csv",
            "final_visual_asset_manifest.csv",
            "final_visual_selection_protocol.json",
        ]:
            copy_if_present(figure_source / name, figure_destination / name)
        if (figure_source / "final_visual_assets").exists():
            shutil.copytree(
                figure_source / "final_visual_assets",
                figure_destination / "final_visual_assets",
                dirs_exist_ok=True,
            )
    if docs_root.exists():
        shutil.copytree(docs_root, stage / "08_protocol_and_figure_notes", dirs_exist_ok=True)
    scripts_out = stage / "09_reproducibility_code"
    scripts_out.mkdir(parents=True, exist_ok=True)
    for script in sorted(code_root.glob("*.py")):
        shutil.copy2(script, scripts_out / script.name)

    main_csf_summary = paired_summary(paired_csf, paired_metrics)
    cross_dice = main_csf_summary[
        (main_csf_summary["scope"] == "cross_domain_20_cells") & (main_csf_summary["metric"] == "dice")
    ].iloc[0]
    rdd_macro_flat = rdd_primary.groupby("method")[["mean_fp_regions_per_image", "micro_box_recall"]].mean()
    readme = "# 0713 反事实有效性修正最终结果\n\n"
    readme += "本包只替换受旧反事实配对生成器影响的结果。六个 baseline 与 self-training 未使用旧 pair manifest，原样复用；所有旧 V4/V5 Ours 派生表均被排除。\n\n"
    readme += "## 完整性检查\n\n"
    readme += f"- V6 主矩阵：{len(main)} 行，即 25 cells x 3 seeds。\n"
    readme += f"- RDD adapted Ours：{len(rdd_ours)} 行，即 5 sources x 3 seeds。\n"
    readme += "- E3 正式消融：75 行；E6：5 行；Ours+ST：15 行。\n"
    readme += "- 受影响 E2：165 个唯一评测作业；合并公平表使用冻结的 min-area=16 口径。\n"
    readme += "- Pair QC：30 条 source-target route 全部通过 target-label-free、surface、valid-background、ignore-overlap 与 support 外不变性门槛。\n\n"
    readme += "## 核心审计数字\n\n"
    readme += (
        f"- 跨域 Dice 相对 CSF-50K：平均差 {cross_dice['raw_delta_ours_minus_other']:+.6f}；"
        f"20 个 cells 中胜 {int(cross_dice['ours_win_cells'])} 个。\n"
    )
    if NEW_OURS_METHOD in rdd_macro_flat.index and "csf50k_full40k" in rdd_macro_flat.index:
        ours_rdd = rdd_macro_flat.loc[NEW_OURS_METHOD]
        csf_rdd = rdd_macro_flat.loc["csf50k_full40k"]
        readme += (
            f"- RDD FP regions/image：Ours {ours_rdd['mean_fp_regions_per_image']:.6f}，"
            f"CSF {csf_rdd['mean_fp_regions_per_image']:.6f}。\n"
        )
        readme += (
            f"- RDD box recall：Ours {ours_rdd['micro_box_recall']:.6f}，"
            f"CSF {csf_rdd['micro_box_recall']:.6f}。\n"
        )
    readme += "\n## 结论边界与图片处理\n\n"
    readme += "Fig. 11 保留冻结的真实 test 样例 ID，但必须重渲染 hard-negative-only 与 Ours 两列。"
    readme += "旧 Fig. 12 全部无效，必须使用 `07_figure_selection` 中的 V6 pair 重建。"
    readme += "旧 RDD 人工审核标签不能转移到新预测区域；若论文继续主张人工核验，需对 V6 候选重新由作者审核。\n"
    (stage / "README_CN.md").write_text(readme, encoding="utf-8-sig")

    old_ours_csv_hits: list[dict[str, object]] = []
    for csv_path in sorted(stage.rglob("*.csv")):
        try:
            frame = pd.read_csv(csv_path)
        except Exception:
            continue
        if "method" not in frame:
            continue
        count = int(frame["method"].astype(str).isin(SUPERSEDED_OURS_METHODS).sum())
        if count:
            old_ours_csv_hits.append(
                {"path": csv_path.relative_to(stage).as_posix(), "rows": count}
            )
    if old_ours_csv_hits:
        raise RuntimeError(f"Superseded Ours rows remain in final CSVs: {old_ours_csv_hits}")

    verification = {
        "status": "passed",
        "main_rows": len(main),
        "main_cells": int(main.groupby(["source", "target"]).ngroups),
        "main_seeds_per_cell": sorted(main.groupby(["source", "target"])["seed"].nunique().unique().tolist()),
        "baseline_methods": sorted(BASELINE_METHODS),
        "old_ours_rows_reused": int((paper_main["method"] == OLD_OURS_METHOD).sum()),
        "old_ours_csv_hits": old_ours_csv_hits,
        "rdd_ours_rows": len(rdd_ours),
        "rdd_hneg_rows": len(rdd_hneg),
        "rdd_audit_candidate_files": rdd_audit_files,
        "e3_rows": len(e3_rows),
        "e6_rows": len(e6_rows),
        "ours_st_rows": len(ours_st_rows),
        "affected_e2_unique_jobs": int(affected_e2["artifact_path"].nunique()),
        "pair_qc_routes": len(pair_qc),
        "pair_qc_checks": qc_checks,
        "manual_review_status": "pending_author_review_for_new_v6_predictions",
    }
    (stage / "00_overview/package_verification.json").write_text(
        json.dumps(verification, indent=2), encoding="utf-8"
    )

    inventory_rows = []
    inventory_path = stage / "00_overview/file_inventory_sha256.csv"
    for path in sorted(stage.rglob("*")):
        if path.is_file() and path != inventory_path:
            inventory_rows.append(
                {
                    "path": path.relative_to(stage).as_posix(),
                    "bytes": path.stat().st_size,
                    "sha256": sha256(path),
                }
            )
    write_csv(pd.DataFrame(inventory_rows), inventory_path)

    if output.exists():
        if output.name != "10_0713_validity_fix":
            raise RuntimeError(f"Refusing to replace unexpected output directory: {output}")
        shutil.rmtree(output)
    stage.replace(output)
    return output


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--v6-root", type=Path, required=True)
    parser.add_argument("--old-root", type=Path, required=True)
    parser.add_argument("--e2-baseline-csv", type=Path, required=True)
    parser.add_argument("--code-root", type=Path, required=True)
    parser.add_argument("--docs-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--replace", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    destination = build(parse_args())
    print(destination)
