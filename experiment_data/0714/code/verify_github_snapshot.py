from __future__ import annotations

import csv
import json
import re
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def csv_rows(relative: str) -> int:
    with (ROOT / relative).open("r", encoding="utf-8-sig", newline="") as handle:
        return sum(1 for _ in csv.DictReader(handle))


def jsonl_rows(relative: str) -> int:
    with (ROOT / relative).open("r", encoding="utf-8") as handle:
        return sum(1 for line in handle if line.strip())


def require(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def main() -> None:
    expected_csv = {
        "results/main_benchmark/run_level_600.csv": 600,
        "results/main_benchmark/cell_means_200.csv": 200,
        "results/main_benchmark/macro_8methods.csv": 8,
        "results/independent_froc/all_methods_minarea16.csv": 6309,
        "results/independent_froc/core_three_methods_offdiagonal_1620.csv": 1620,
        "results/independent_froc/macro_threshold_grid_27.csv": 27,
        "results/independent_froc/budget_interpolation_6.csv": 6,
        "results/rdd2022_stress_test/run_level_75.csv": 75,
        "results/rdd2022_stress_test/macro_5methods.csv": 5,
        "results/rdd2022_stress_test/per_image_source_manifest_30.csv": 30,
        "results/mechanism_ablation/run_level_75.csv": 75,
        "results/mechanism_ablation/cell_means_25.csv": 25,
        "results/mechanism_ablation/macro_5variants.csv": 5,
        "results/mechanism_ablation/effects_relative_to_hneg_80.csv": 80,
        "results/pair_validity/route_qc_30.csv": 30,
        "figures/source_data/fig11_final_manifest_40.csv": 40,
        "figures/source_data/fig12_scale_consistent_selection_7.csv": 7,
    }
    for relative, expected in expected_csv.items():
        actual = csv_rows(relative)
        require(actual == expected, f"Row count mismatch: {relative}: {actual} != {expected}")

    expected_jsonl = {
        "protocol/dataset_split_manifests/cracktree260.jsonl": 260,
        "protocol/dataset_split_manifests/crack500.jsonl": 3368,
        "protocol/dataset_split_manifests/crackls315.jsonl": 315,
        "protocol/dataset_split_manifests/cfd.jsonl": 118,
        "protocol/dataset_split_manifests/s2ds_crack.jsonl": 188,
        "protocol/dataset_split_manifests/rdd2022_role_manifest.jsonl": 38385,
    }
    for relative, expected in expected_jsonl.items():
        actual = jsonl_rows(relative)
        require(actual == expected, f"JSONL count mismatch: {relative}: {actual} != {expected}")

    omitted = ROOT / "results/rdd2022_stress_test/per_image_guard_and_hneg_30runs.csv"
    require(not omitted.exists(), "The 61.4 MiB per-image CSV must remain outside Git history")

    with (ROOT / "metadata/manuscript_result_crosswalk.csv").open(
        "r", encoding="utf-8-sig", newline=""
    ) as handle:
        crosswalk = list(csv.DictReader(handle))
    by_id = {row["claim_id"]: row for row in crosswalk}
    numeric = [row for row in crosswalk if row["claim_id"] not in {"M18", "M19"}]
    require(numeric and all(row["status"] == "PASS" for row in numeric), "Numeric crosswalk failed")
    require(by_id["M18"]["status"] == "BLOCKED", "Mask-count blocker is missing")
    require(by_id["M19"]["status"] == "BLOCKED", "RDD-audit blocker is missing")

    readiness = json.loads(
        (ROOT / "metadata/publication_readiness.json").read_text(encoding="utf-8")
    )
    require(readiness["status"] == "blocked_before_publication", "RC blocker status was lost")
    require(len(readiness["blockers"]) == 3, "Expected three publication blockers")

    forbidden = {
        "server hostname": re.compile(r"connect\.cqa1\.seetacloud\.com", re.I),
        "Windows user path": re.compile(r"C:\\Users\\", re.I),
        "private key": re.compile(r"BEGIN [A-Z ]*PRIVATE KEY", re.I),
    }
    text_suffixes = {".csv", ".json", ".jsonl", ".md", ".txt", ".py", ".yaml", ".yml", ".cff"}
    for path in ROOT.rglob("*"):
        if not path.is_file() or path.suffix.lower() not in text_suffixes:
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        for label, pattern in forbidden.items():
            require(not pattern.search(text), f"Forbidden {label} in {path.relative_to(ROOT)}")

    print(
        json.dumps(
            {
                "github_snapshot": "PASS",
                "tracked_csv_checks": len(expected_csv),
                "split_manifest_checks": len(expected_jsonl),
                "quantitative_crosswalk": "PASS",
                "publication_status": readiness["status"],
                "publication_blockers": len(readiness["blockers"]),
                "large_per_image_csv_committed": False,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
