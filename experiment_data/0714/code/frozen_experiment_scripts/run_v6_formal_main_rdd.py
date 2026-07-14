from __future__ import annotations

import argparse
import importlib.util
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
OUT_ROOT = ROOT / "supplement_results_v6/formal_main_rdd"
RUN_ROOT = OUT_ROOT / "runs"
STATE = RUN_ROOT / "state.jsonl"
SEEDS = [0, 1, 2]
SOURCES = ["cracktree260", "crack500", "crackls315", "cfd", "s2ds_crack"]
TARGETS = list(SOURCES)
PILOT_CELLS = {
    ("cfd", "s2ds_crack"),
    ("crack500", "crackls315"),
    ("crackls315", "cfd"),
    ("cracktree260", "crack500"),
    ("s2ds_crack", "cracktree260"),
}


def load_core():
    path = ROOT / "supplement_experiments_20260713/scripts/run_v6_validity_pilot.py"
    spec = importlib.util.spec_from_file_location("v6_pilot_core", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


CORE = load_core()


def rel(path: Path) -> str:
    return str(path.relative_to(ROOT)).replace("\\", "/")


def state(event: str, **payload: Any) -> None:
    RUN_ROOT.mkdir(parents=True, exist_ok=True)
    row = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "event": event, **payload}
    with STATE.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(row, flush=True)


def baseline(source: str, seed: int) -> Path:
    if seed == 0:
        return ROOT / f"supplement_results_v4/seed0_baselines/baselines/{source}/csf50k_full40k/seed0"
    return ROOT / f"comparisons/outputs/final_baseline_results/baselines/{source}/csf50k_full40k/seed{seed}"


def formal_model(source: str, target: str, seed: int, family: str) -> Path:
    return OUT_ROOT / f"models/{family}/{source}_to_{target}/seed{seed}"


def pilot_main_model(source: str, target: str) -> Path:
    return ROOT / f"supplement_results_v6/pilot/models/{source}_to_{target}/seed0"


def pilot_main_metric(source: str, target: str) -> Path:
    return ROOT / (
        "supplement_results_v6/pilot/metrics/benchmark/cf_crackguard_native_safe_v6/"
        f"{source}_to_{target}/seed0/metrics.csv"
    )


def main_model(source: str, target: str, seed: int) -> Path:
    if seed == 0 and (source, target) in PILOT_CELLS:
        return pilot_main_model(source, target)
    return formal_model(source, target, seed, "main_ours")


def main_metric(source: str, target: str, seed: int) -> Path:
    if seed == 0 and (source, target) in PILOT_CELLS:
        return pilot_main_metric(source, target)
    return OUT_ROOT / f"metrics/main_ours/{source}_to_{target}/seed{seed}/metrics.csv"


def pilot_rdd_model(source: str) -> Path:
    return ROOT / f"supplement_results_v6/pilot/models/{source}_to_rdd2022_field/seed0"


def pilot_rdd_metric(source: str) -> Path:
    return ROOT / (
        "supplement_results_v6/pilot/metrics/rdd/cf_crackguard_native_safe_v6/"
        f"{source}/seed0"
    )


def rdd_model(source: str, seed: int) -> Path:
    if seed == 0:
        return pilot_rdd_model(source)
    return formal_model(source, "rdd2022_field", seed, "rdd_ours")


def rdd_metric_dir(source: str, seed: int) -> Path:
    if seed == 0:
        return pilot_rdd_metric(source)
    return OUT_ROOT / f"metrics/rdd_ours/{source}/seed{seed}"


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


def train_command(source: str, target: str, seed: int, out_dir: Path) -> list[str]:
    config = CORE.CONFIGS[target]
    command = [
        PYTHON,
        "supplement_experiments_20260713/scripts/train_cf_crackguard_v6.py",
        "--source-manifest",
        CORE.DATASETS[source],
        "--synthetic-manifest",
        "database/canonical/manifests/csf50k_full.jsonl",
        "--cf-manifest",
        rel(CORE.pair_root(source, target) / "manifest.jsonl"),
        "--init-checkpoint",
        rel(baseline(source, seed) / "best.pt"),
        "--out-dir",
        rel(out_dir),
        "--epochs",
        "1",
        "--batch-size",
        str(config["batch_size"]),
        "--image-size",
        str(config["image_size"]),
        "--lr",
        str(config["lr"]),
        "--seed",
        str(seed),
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


def fuse(source: str, target: str, seed: int, root: Path, family: str) -> Path:
    guard = root / "guard"
    final = root / "final"
    if (final / "best.pt").exists() and (final / "run_config.json").exists():
        return final
    base = baseline(source, seed)
    base_state = torch.load(base / "best.pt", map_location="cpu", weights_only=True)
    guard_state = torch.load(guard / "best.pt", map_location="cpu", weights_only=True)
    alpha = float(CORE.CONFIGS[target]["alpha"])
    merged = {
        key: (1.0 - alpha) * value + alpha * guard_state[key]
        if torch.is_floating_point(value)
        else value
        for key, value in base_state.items()
    }
    final.mkdir(parents=True, exist_ok=True)
    torch.save(merged, final / "best.pt")
    config = json.loads((base / "run_config.json").read_text(encoding="utf-8"))
    guard_config = json.loads((guard / "run_config.json").read_text(encoding="utf-8"))
    config.update(
        {
            "method_family": family,
            "source": source,
            "target": target,
            "seed": seed,
            "base_run": rel(base),
            "guard_run": rel(guard),
            "counterfactual_manifest": rel(CORE.pair_root(source, target) / "manifest.jsonl"),
            "fusion_alpha": alpha,
            "target_labels_used_for_pair_generation_or_selection": False,
            "counterfactual_validity": "support subset of surface and teacher-valid background",
            "guard_config": guard_config,
        }
    )
    (final / "run_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    return final


def benchmark_eval(source: str, target: str, seed: int, final: Path, out_csv: Path) -> list[str]:
    return [
        PYTHON,
        "comparisons/scripts/evaluate_checkpoint_v2_fp.py",
        "--run-dir",
        rel(final),
        "--source",
        source,
        "--method",
        "cf_crackguard_native_safe_v6",
        "--seed",
        str(seed),
        "--out-csv",
        rel(out_csv),
        "--image-size",
        "256",
        "--batch-size",
        "96",
        "--num-workers",
        "6",
        "--target",
        f"{target}={CORE.DATASETS[target]}",
    ]


def rdd_eval(source: str, seed: int, final: Path, out_dir: Path) -> list[str]:
    return [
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
        str(seed),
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


def ensure_main(source: str, target: str, seed: int, log: Path) -> None:
    metric = main_metric(source, target, seed)
    if metric.exists():
        return
    root = main_model(source, target, seed)
    guard = root / "guard"
    if not ((guard / "best.pt").exists() and (guard / "run_config.json").exists()):
        run_command(train_command(source, target, seed, guard), log)
    final = fuse(source, target, seed, root, "CF-CrackGuard-native-safe-v6")
    metric.parent.mkdir(parents=True, exist_ok=True)
    run_command(benchmark_eval(source, target, seed, final, metric), log)


def ensure_rdd(source: str, seed: int, log: Path) -> None:
    output = rdd_metric_dir(source, seed)
    if (output / "rdd_summary.csv").exists():
        return
    root = rdd_model(source, seed)
    guard = root / "guard"
    if not ((guard / "best.pt").exists() and (guard / "run_config.json").exists()):
        run_command(train_command(source, "rdd2022_field", seed, guard), log)
    final = fuse(source, "rdd2022_field", seed, root, "CF-CrackGuard-RDD-native-safe-v6")
    run_command(rdd_eval(source, seed, final, output), log)


def pair_rows() -> list[dict[str, Any]]:
    rows = []
    for source in SOURCES:
        for target in TARGETS + ["rdd2022_field"]:
            config = CORE.CONFIGS[target]
            rows.append(
                {
                    "source": source,
                    "target": target,
                    "samples": config["samples"],
                    "complete": CORE.pair_complete(source, target),
                    "ready": CORE.background_manifest(source, target).exists()
                    and CORE.mask_bank(source).exists()
                    and (baseline(source, 0) / "best.pt").exists(),
                    "estimated_work": int(config["samples"]) * int(config["image_size"]),
                }
            )
    rows.sort(key=lambda item: item["estimated_work"], reverse=True)
    return rows


def job_rows() -> list[dict[str, Any]]:
    rows = []
    for seed in SEEDS:
        for source in SOURCES:
            for target in TARGETS:
                config = CORE.CONFIGS[target]
                rows.append(
                    {
                        "family": "main",
                        "source": source,
                        "target": target,
                        "seed": seed,
                        "complete": main_metric(source, target, seed).exists(),
                        "ready": CORE.pair_complete(source, target)
                        and (baseline(source, seed) / "best.pt").exists(),
                        "estimated_work": int(config["samples"]) * int(config["image_size"]),
                    }
                )
        for source in SOURCES:
            config = CORE.CONFIGS["rdd2022_field"]
            rows.append(
                {
                    "family": "rdd",
                    "source": source,
                    "target": "rdd2022_field",
                    "seed": seed,
                    "complete": (rdd_metric_dir(source, seed) / "rdd_summary.csv").exists(),
                    "ready": CORE.pair_complete(source, "rdd2022_field")
                    and (baseline(source, seed) / "best.pt").exists(),
                    "estimated_work": int(config["samples"]) * int(config["image_size"]),
                }
            )
    rows.sort(key=lambda item: item["estimated_work"], reverse=True)
    return rows


def summarize() -> None:
    main_frames = []
    for seed in SEEDS:
        for source in SOURCES:
            for target in TARGETS:
                path = main_metric(source, target, seed)
                frame = pd.read_csv(path)
                frame["formal_metric_file"] = rel(path)
                main_frames.append(frame)
    if len(main_frames) != 75:
        raise RuntimeError(f"Expected 75 main rows, found {len(main_frames)}")
    summary = OUT_ROOT / "summaries"
    summary.mkdir(parents=True, exist_ok=True)
    main = pd.concat(main_frames, ignore_index=True)
    main.to_csv(summary / "main_ours_all_75_rows.csv", index=False)
    metrics = [name for name in ["dice", "cldice", "boundary_f1", "fp_rate", "hard_bg_fp_rate", "dice_at_fp_010", "cldice_at_fp_010"] if name in main]
    stats = main.groupby(["source", "target"])[metrics].agg(["mean", "std", "count"])
    stats.columns = ["_".join(column) for column in stats.columns.to_flat_index()]
    stats.reset_index().to_csv(summary / "main_ours_25cell_mean_std.csv", index=False)

    rdd_frames = []
    for seed in SEEDS:
        for source in SOURCES:
            path = rdd_metric_dir(source, seed) / "rdd_summary.csv"
            frame = pd.read_csv(path)
            frame = frame[(frame["threshold_mode"] == "source_val") & (frame["min_area"] == 25)]
            frame["formal_metric_file"] = rel(path)
            rdd_frames.append(frame)
    rdd = pd.concat(rdd_frames, ignore_index=True)
    if len(rdd) != 15:
        raise RuntimeError(f"Expected 15 RDD primary rows, found {len(rdd)}")
    rdd.to_csv(summary / "rdd_ours_primary_15_rows.csv", index=False)
    rdd_stats = rdd.groupby("source")[["mean_fp_regions_per_image", "micro_box_recall"]].agg(["mean", "std", "count"])
    rdd_stats.columns = ["_".join(column) for column in rdd_stats.columns.to_flat_index()]
    rdd_stats.reset_index().to_csv(summary / "rdd_ours_source_mean_std.csv", index=False)

    qc_rows = []
    for source in SOURCES:
        for target in TARGETS + ["rdd2022_field"]:
            path = CORE.pair_root(source, target) / "qc.json"
            row = json.loads(path.read_text(encoding="utf-8"))
            row.update({"source": source, "target": target, "qc_file": rel(path)})
            qc_rows.append(row)
    pd.DataFrame(qc_rows).to_csv(summary / "pair_qc_all_30_routes.csv", index=False)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    RUN_ROOT.mkdir(parents=True, exist_ok=True)
    pairs = pair_rows()
    jobs = job_rows()
    report = {
        "pair_routes": len(pairs),
        "pairs_complete": sum(row["complete"] for row in pairs),
        "pairs_ready": sum(row["ready"] for row in pairs),
        "jobs": len(jobs),
        "jobs_complete": sum(row["complete"] for row in jobs),
        "jobs_ready_now": sum(row["ready"] and not row["complete"] for row in jobs),
        "main_jobs": sum(row["family"] == "main" for row in jobs),
        "rdd_jobs": sum(row["family"] == "rdd" for row in jobs),
        "target_labels_used": False,
    }
    (RUN_ROOT / "pair_manifest.json").write_text(json.dumps(pairs, indent=2), encoding="utf-8")
    (RUN_ROOT / "job_manifest.json").write_text(json.dumps(jobs, indent=2), encoding="utf-8")
    (RUN_ROOT / "dry_run_summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    if args.dry_run:
        return
    if not all(row["ready"] for row in pairs):
        raise RuntimeError("One or more pair routes are blocked")

    state("start", **report)
    for index, row in enumerate(pairs, start=1):
        if row["complete"]:
            continue
        source, target = row["source"], row["target"]
        log = RUN_ROOT / f"logs/pairs__{source}_to_{target}.log"
        state("pair_start", index=index, total=len(pairs), source=source, target=target)
        CORE.ensure_pairs(source, target, log)
        state("pair_done", index=index, total=len(pairs), source=source, target=target)

    jobs = job_rows()
    if not all(row["ready"] or row["complete"] for row in jobs):
        raise RuntimeError("One or more formal jobs remain blocked after pair generation")
    for index, row in enumerate(jobs, start=1):
        if row["complete"]:
            continue
        source, target, seed = row["source"], row["target"], row["seed"]
        family = row["family"]
        log = RUN_ROOT / f"logs/{family}__{source}_to_{target}__seed{seed}.log"
        state("job_start", index=index, total=len(jobs), family=family, source=source, target=target, seed=seed)
        if family == "main":
            ensure_main(source, target, seed, log)
        else:
            ensure_rdd(source, seed, log)
        state("job_done", index=index, total=len(jobs), family=family, source=source, target=target, seed=seed)

    summarize()
    done = {
        "status": "all_done",
        "main_rows": 75,
        "rdd_primary_rows": 15,
        "pair_routes": 30,
        "target_labels_used": False,
        "completed_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    (OUT_ROOT / "all_done.json").write_text(json.dumps(done, indent=2), encoding="utf-8")
    state("all_done", **done)


if __name__ == "__main__":
    main()
