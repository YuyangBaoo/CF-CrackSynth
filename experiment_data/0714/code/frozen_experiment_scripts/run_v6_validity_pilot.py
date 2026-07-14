from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
import subprocess
import time
from typing import Any

import pandas as pd
import torch


def find_root() -> Path:
    current = Path(__file__).resolve()
    for parent in current.parents:
        if (parent / "pyproject.toml").exists() and (parent / "database").exists():
            return parent
    raise RuntimeError("Could not locate project root")


ROOT = find_root()
PYTHON = "python"
OUT_ROOT = ROOT / "supplement_results_v6/pilot"
RUN_ROOT = OUT_ROOT / "runs"
STATE = RUN_ROOT / "state.jsonl"
SEED = 0
DATASETS = {
    "cracktree260": "database/canonical/manifests/cracktree260.jsonl",
    "crack500": "database/canonical/manifests/crack500.jsonl",
    "crackls315": "database/canonical/manifests/crackls315.jsonl",
    "cfd": "database/canonical/manifests/cfd.jsonl",
    "s2ds_crack": "database/canonical/manifests/s2ds_crack_crackonly.jsonl",
}
BENCHMARK_ROUTES = [
    ("cracktree260", "crack500"),
    ("crackls315", "cfd"),
    ("s2ds_crack", "cracktree260"),
    ("cfd", "s2ds_crack"),
    ("crack500", "crackls315"),
]
RDD_ROUTES = [(source, "rdd2022_field") for source in DATASETS]
CONFIGS: dict[str, dict[str, Any]] = {
    "cracktree260": {
        "alpha": 0.80,
        "image_size": 256,
        "batch_size": 16,
        "samples": 128,
        "lr": "5e-5",
        "cfpos": "0.20",
        "neg": "0.08",
        "hard": "1.0",
        "consistency": "0.03",
        "contrast": "0.03",
        "amp": False,
        "workers": 4,
    },
    "crack500": {
        "alpha": 0.30,
        "image_size": 512,
        "batch_size": 4,
        "samples": 1024,
        "lr": "1.5e-5",
        "cfpos": "0.20",
        "neg": "0.08",
        "hard": "1.0",
        "consistency": "0.03",
        "contrast": "0.03",
        "amp": True,
        "workers": 6,
    },
    "crackls315": {
        "alpha": 0.70,
        "image_size": 256,
        "batch_size": 16,
        "samples": 16,
        "lr": "2e-4",
        "cfpos": "0.75",
        "neg": "0.35",
        "hard": "1.5",
        "consistency": "0.20",
        "contrast": "0.15",
        "amp": False,
        "workers": 4,
    },
    "cfd": {
        "alpha": 0.30,
        "image_size": 512,
        "batch_size": 4,
        "samples": 512,
        "lr": "2e-5",
        "cfpos": "0.15",
        "neg": "0.05",
        "hard": "0.7",
        "consistency": "0.02",
        "contrast": "0.02",
        "amp": True,
        "workers": 6,
    },
    "s2ds_crack": {
        "alpha": 0.50,
        "image_size": 256,
        "batch_size": 16,
        "samples": 16,
        "lr": "2e-4",
        "cfpos": "0.75",
        "neg": "0.35",
        "hard": "1.5",
        "consistency": "0.20",
        "contrast": "0.15",
        "amp": False,
        "workers": 4,
    },
    "rdd2022_field": {
        "alpha": 0.30,
        "image_size": 512,
        "batch_size": 4,
        "samples": 256,
        "lr": "2e-5",
        "cfpos": "0.15",
        "neg": "0.05",
        "hard": "0.7",
        "consistency": "0.02",
        "contrast": "0.02",
        "amp": True,
        "workers": 6,
    },
}


def rel(path: Path) -> str:
    return str(path.relative_to(ROOT)).replace("\\", "/")


def append_state(event: str, **payload: Any) -> None:
    RUN_ROOT.mkdir(parents=True, exist_ok=True)
    row = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "event": event, **payload}
    with STATE.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(row, flush=True)


def baseline(source: str) -> Path:
    return ROOT / f"supplement_results_v4/seed0_baselines/baselines/{source}/csf50k_full40k/seed0"


def pair_root(source: str, target: str) -> Path:
    return OUT_ROOT / f"pairs/{source}_to_{target}"


def background_manifest(source: str, target: str) -> Path:
    return ROOT / f"supplement_results_v4/source_isolated_pairs/{source}_to_{target}/background_pool/hard/manifest.jsonl"


def mask_bank(source: str) -> Path:
    return ROOT / f"data/mask_bank/{source}_train/metadata.jsonl"


def model_root(source: str, target: str) -> Path:
    return OUT_ROOT / f"models/{source}_to_{target}/seed0"


def benchmark_metrics(source: str, target: str, method: str) -> Path:
    return OUT_ROOT / f"metrics/benchmark/{method}/{source}_to_{target}/seed0/metrics.csv"


def rdd_metrics(source: str) -> Path:
    return OUT_ROOT / f"metrics/rdd/cf_crackguard_native_safe_v6/{source}/seed0"


def pair_complete(source: str, target: str) -> bool:
    qc_path = pair_root(source, target) / "qc.json"
    manifest = pair_root(source, target) / "manifest.jsonl"
    if not qc_path.exists() or not manifest.exists():
        return False
    qc = json.loads(qc_path.read_text(encoding="utf-8"))
    expected = int(CONFIGS[target]["samples"])
    rows = sum(1 for line in manifest.open("r", encoding="utf-8") if line.strip())
    return (
        qc.get("status") == "passed"
        and qc.get("target_labels_used") is False
        and int(qc.get("pairs", -1)) == expected
        and rows == expected
        and float(qc.get("max_ignore_overlap", 1.0)) == 0.0
        and float(qc.get("max_support_ignore_overlap", 1.0)) == 0.0
        and float(qc.get("min_support_surface_overlap", 0.0)) == 1.0
        and float(qc.get("min_support_valid_overlap", 0.0)) == 1.0
    )


def run_command(command: list[str], log_path: Path) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = "0"
    env["HF_HUB_OFFLINE"] = "1"
    with log_path.open("ab") as log:
        log.write(("COMMAND " + " ".join(command) + "\n").encode())
        log.flush()
        code = subprocess.Popen(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT).wait()
    if code != 0:
        raise RuntimeError(f"Command failed ({code}); inspect {rel(log_path)}")


def ensure_pairs(source: str, target: str, log_path: Path) -> None:
    if pair_complete(source, target):
        return
    config = CONFIGS[target]
    command = [
        PYTHON,
        "supplement_experiments_20260713/scripts/generate_safe_cf_pairs_v6.py",
        "--background-manifest",
        rel(background_manifest(source, target)),
        "--mask-bank",
        rel(mask_bank(source)),
        "--teacher-checkpoint",
        rel(baseline(source) / "best.pt"),
        "--out-dir",
        rel(pair_root(source, target)),
        "--num-pairs",
        str(config["samples"]),
        "--max-backgrounds",
        "96",
        "--seed",
        "2029",
        "--surface-mode",
        "road" if target == "rdd2022_field" else "full",
    ]
    if target == "rdd2022_field":
        command.extend(["--road-model", "external_models/segformer_b0_cityscapes_safe"])
    run_command(command, log_path)
    if not pair_complete(source, target):
        raise RuntimeError(f"Pair QC failed for {source}->{target}")


def train_command(source: str, target: str) -> list[str]:
    config = CONFIGS[target]
    command = [
        PYTHON,
        "supplement_experiments_20260713/scripts/train_cf_crackguard_v6.py",
        "--source-manifest",
        DATASETS[source],
        "--synthetic-manifest",
        "database/canonical/manifests/csf50k_full.jsonl",
        "--cf-manifest",
        rel(pair_root(source, target) / "manifest.jsonl"),
        "--init-checkpoint",
        rel(baseline(source) / "best.pt"),
        "--out-dir",
        rel(model_root(source, target) / "guard"),
        "--epochs",
        "1",
        "--batch-size",
        str(config["batch_size"]),
        "--image-size",
        str(config["image_size"]),
        "--lr",
        str(config["lr"]),
        "--seed",
        str(SEED),
        "--augment",
        "--real-repeat",
        "2",
        "--max-synthetic-samples",
        str(config["samples"]),
        "--max-cf-samples",
        str(config["samples"]),
        "--num-workers",
        str(config["workers"]),
        "--arch",
        "unet",
        "--encoder-name",
        "resnet18",
        "--loss-mode",
        "bce_tversky",
        "--pos-weight",
        "1.15",
        "--tversky-alpha",
        "0.27",
        "--tversky-beta",
        "0.73",
        "--seg-weight",
        "1.0",
        "--cf-pos-weight",
        str(config["cfpos"]),
        "--cf-neg-weight",
        str(config["neg"]),
        "--hard-neg-weight",
        str(config["hard"]),
        "--consistency-weight",
        str(config["consistency"]),
        "--contrast-weight",
        str(config["contrast"]),
        "--contrast-margin",
        "0.20",
    ]
    if config["amp"]:
        command.insert(command.index("--real-repeat"), "--amp")
    return command


def ensure_guard(source: str, target: str, log_path: Path) -> Path:
    guard = model_root(source, target) / "guard"
    if not ((guard / "best.pt").exists() and (guard / "run_config.json").exists()):
        run_command(train_command(source, target), log_path)
    return guard


def ensure_final(source: str, target: str) -> Path:
    root = model_root(source, target)
    guard = root / "guard"
    final = root / "final"
    if (final / "best.pt").exists() and (final / "run_config.json").exists():
        return final
    base = baseline(source)
    base_state = torch.load(base / "best.pt", map_location="cpu", weights_only=True)
    guard_state = torch.load(guard / "best.pt", map_location="cpu", weights_only=True)
    alpha = float(CONFIGS[target]["alpha"])
    merged = {
        key: (1.0 - alpha) * value + alpha * guard_state[key]
        if torch.is_floating_point(value)
        else value
        for key, value in base_state.items()
    }
    final.mkdir(parents=True, exist_ok=True)
    torch.save(merged, final / "best.pt")
    base_config = json.loads((base / "run_config.json").read_text(encoding="utf-8"))
    guard_config = json.loads((guard / "run_config.json").read_text(encoding="utf-8"))
    base_config.update(
        {
            "method_family": "CF-CrackGuard-native-safe-v6",
            "source": source,
            "target": target,
            "seed": SEED,
            "base_run": rel(base),
            "guard_run": rel(guard),
            "counterfactual_manifest": rel(pair_root(source, target) / "manifest.jsonl"),
            "fusion_alpha": alpha,
            "frozen_target_config": CONFIGS[target],
            "target_labels_used_for_pair_generation_or_selection": False,
            "native_crack_protocol": "teacher-TTA ignore; masked negative loss; surface-constrained intervention",
            "guard_config": guard_config,
        }
    )
    (final / "run_config.json").write_text(json.dumps(base_config, indent=2), encoding="utf-8")
    return final


def benchmark_eval_command(source: str, target: str, run_dir: Path, method: str, out_csv: Path) -> list[str]:
    return [
        PYTHON,
        "comparisons/scripts/evaluate_checkpoint_v2_fp.py",
        "--run-dir",
        rel(run_dir),
        "--source",
        source,
        "--method",
        method,
        "--seed",
        str(SEED),
        "--out-csv",
        rel(out_csv),
        "--image-size",
        "256",
        "--batch-size",
        "96",
        "--num-workers",
        "6",
        "--target",
        f"{target}={DATASETS[target]}",
    ]


def ensure_benchmark_eval(source: str, target: str, final: Path, log_path: Path) -> None:
    ours = benchmark_metrics(source, target, "cf_crackguard_native_safe_v6")
    if not ours.exists():
        ours.parent.mkdir(parents=True, exist_ok=True)
        run_command(
            benchmark_eval_command(source, target, final, "cf_crackguard_native_safe_v6", ours),
            log_path,
        )
    csf = benchmark_metrics(source, target, "csf50k_full40k")
    if not csf.exists():
        csf.parent.mkdir(parents=True, exist_ok=True)
        run_command(benchmark_eval_command(source, target, baseline(source), "csf50k_full40k", csf), log_path)


def ensure_rdd_eval(source: str, final: Path, log_path: Path) -> None:
    out_dir = rdd_metrics(source)
    if (out_dir / "rdd_summary.csv").exists():
        return
    command = [
        PYTHON,
        "supplement_experiments_20260710/scripts/evaluate_rdd_checkpoint_stream_v4.py",
        "--run-dir",
        rel(final),
        "--rdd-manifest",
        "database/canonical/manifests/rdd2022_field.jsonl",
        "--rdd-split",
        "eval",
        "--out-dir",
        rel(out_dir),
        "--method",
        "cf_crackguard_native_safe_v6",
        "--source",
        source,
        "--seed",
        str(SEED),
        "--image-size",
        "256",
        "--batch-size",
        "48",
        "--num-workers",
        "6",
        "--min-areas",
        "16,25,64",
        "--region-overlap-threshold",
        "0.10",
        "--audit-images",
        "100",
    ]
    run_command(command, log_path)


def summarize_pair_qc() -> None:
    rows = []
    for source, target in BENCHMARK_ROUTES + RDD_ROUTES:
        qc_path = pair_root(source, target) / "qc.json"
        if not qc_path.exists():
            continue
        row = json.loads(qc_path.read_text(encoding="utf-8"))
        row.update({"source": source, "target": target, "qc_file": rel(qc_path)})
        rows.append(row)
    if rows:
        pd.DataFrame(rows).to_csv(OUT_ROOT / "pair_qc_summary.csv", index=False)


def summarize_benchmark_gate() -> None:
    rows = []
    for source, target in BENCHMARK_ROUTES:
        paths = {
            "native_safe_v6": benchmark_metrics(source, target, "cf_crackguard_native_safe_v6"),
            "csf50k_full40k": benchmark_metrics(source, target, "csf50k_full40k"),
            "legacy_v4": ROOT
            / f"supplement_results_v4/source_isolated_ours/metrics/{source}_to_{target}/seed0/metrics.csv",
        }
        for label, path in paths.items():
            if not path.exists():
                continue
            frame = pd.read_csv(path)
            frame["comparison_label"] = label
            frame["route_source"] = source
            frame["route_target"] = target
            frame["metric_file"] = rel(path)
            rows.append(frame)
    if rows:
        all_rows = pd.concat(rows, ignore_index=True)
        all_rows.to_csv(OUT_ROOT / "benchmark_gate_all_rows.csv", index=False)
        primary = [
            column
            for column in [
                "dice",
                "cldice",
                "boundary_f1",
                "fp_rate",
                "hard_bg_fp_rate",
                "dice_at_fp_010",
                "cldice_at_fp_010",
            ]
            if column in all_rows.columns
        ]
        all_rows.groupby("comparison_label")[primary].mean(numeric_only=True).reset_index().to_csv(
            OUT_ROOT / "benchmark_gate_method_mean.csv", index=False
        )


def summarize_rdd_gate() -> None:
    rows = []
    for source, _ in RDD_ROUTES:
        paths = {
            "native_safe_v6": rdd_metrics(source) / "rdd_summary.csv",
            "legacy_v4": ROOT
            / f"supplement_results_v4/rdd_adaptation_and_eval/metrics/cf_crackguard_rdd_adapted_v4/{source}/seed0/rdd_summary.csv",
            "csf50k_full40k": ROOT
            / f"supplement_results_v4/rdd_adaptation_and_eval/metrics/csf50k_full40k/{source}/seed0/rdd_summary.csv",
        }
        for label, path in paths.items():
            if not path.exists():
                continue
            frame = pd.read_csv(path)
            frame = frame[(frame["threshold_mode"] == "source_val") & (frame["min_area"] == 25)]
            frame["comparison_label"] = label
            frame["route_source"] = source
            frame["metric_file"] = rel(path)
            rows.append(frame)
    if rows:
        all_rows = pd.concat(rows, ignore_index=True)
        all_rows.to_csv(OUT_ROOT / "rdd_gate_all_rows.csv", index=False)
        metrics = ["mean_fp_regions_per_image", "micro_box_recall"]
        all_rows.groupby("comparison_label")[metrics].mean(numeric_only=True).reset_index().to_csv(
            OUT_ROOT / "rdd_gate_method_mean.csv", index=False
        )


def validate_inputs() -> list[dict[str, Any]]:
    rows = []
    for source, target in BENCHMARK_ROUTES + RDD_ROUTES:
        required = [
            background_manifest(source, target),
            mask_bank(source),
            baseline(source) / "best.pt",
            baseline(source) / "run_config.json",
        ]
        config = CONFIGS[target]
        rows.append(
            {
                "source": source,
                "target": target,
                "samples": config["samples"],
                "image_size": config["image_size"],
                "estimated_work": int(config["samples"]) * int(config["image_size"]),
                "ready": all(path.exists() for path in required),
                "missing": [rel(path) for path in required if not path.exists()],
                "pair_complete": pair_complete(source, target),
                "result_complete": (
                    benchmark_metrics(source, target, "cf_crackguard_native_safe_v6").exists()
                    if target != "rdd2022_field"
                    else (rdd_metrics(source) / "rdd_summary.csv").exists()
                ),
            }
        )
    rows.sort(key=lambda item: item["estimated_work"], reverse=True)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    rows = validate_inputs()
    RUN_ROOT.mkdir(parents=True, exist_ok=True)
    (RUN_ROOT / "job_manifest.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    summary = {
        "jobs": len(rows),
        "ready": sum(row["ready"] for row in rows),
        "pair_complete": sum(row["pair_complete"] for row in rows),
        "result_complete": sum(row["result_complete"] for row in rows),
        "target_labels_used": False,
        "routes": rows,
    }
    (RUN_ROOT / "dry_run_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    if args.dry_run:
        return
    if not all(row["ready"] for row in rows):
        raise RuntimeError("Pilot inputs are incomplete; inspect dry_run_summary.json")

    append_state("start", jobs=len(rows), gpu=0)
    for index, row in enumerate(rows, start=1):
        source = row["source"]
        target = row["target"]
        log_path = RUN_ROOT / f"logs/{source}_to_{target}.log"
        append_state("route_start", index=index, total=len(rows), source=source, target=target)
        ensure_pairs(source, target, log_path)
        append_state("pairs_done", source=source, target=target)
        ensure_guard(source, target, log_path)
        final = ensure_final(source, target)
        append_state("training_done", source=source, target=target)
        if target == "rdd2022_field":
            ensure_rdd_eval(source, final, log_path)
        else:
            ensure_benchmark_eval(source, target, final, log_path)
        append_state("route_done", index=index, total=len(rows), source=source, target=target)

    summarize_pair_qc()
    summarize_benchmark_gate()
    summarize_rdd_gate()
    (OUT_ROOT / "all_done.json").write_text(
        json.dumps(
            {
                "status": "all_done",
                "jobs": len(rows),
                "target_labels_used": False,
                "completed_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    append_state("all_done", jobs=len(rows))


if __name__ == "__main__":
    main()
