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
OUT_ROOT = ROOT / "supplement_results_v6/formal_extras"
RUN_ROOT = OUT_ROOT / "runs"
STATE = RUN_ROOT / "state.jsonl"
SEEDS = [0, 1, 2]
SOURCES = ["cracktree260", "crack500", "crackls315", "cfd", "s2ds_crack"]
CELLS = [
    ("cfd", "s2ds_crack"),
    ("crack500", "crackls315"),
    ("crackls315", "cfd"),
    ("cracktree260", "crack500"),
    ("s2ds_crack", "cracktree260"),
]
E3_VARIANTS = ["h_neg_only", "h_pair_no_cf", "h_pair_neg_cf", "h_pair_neg_cf_fp"]


def load_module(name: str, relative_path: str):
    path = ROOT / relative_path
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


FORMAL = load_module("v6_formal_core", "supplement_experiments_20260713/scripts/run_v6_formal_main_rdd.py")
CORE = FORMAL.CORE


def rel(path: Path) -> str:
    return str(path.relative_to(ROOT)).replace("\\", "/")


def state(event: str, **payload: Any) -> None:
    RUN_ROOT.mkdir(parents=True, exist_ok=True)
    row = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "event": event, **payload}
    with STATE.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(row, flush=True)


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


def e3_weights(target: str, variant: str) -> dict[str, str]:
    config = CORE.CONFIGS[target]
    weights = {
        "cfpos": str(config["cfpos"]),
        "neg": str(config["neg"]),
        "hard": str(config["hard"]),
        "consistency": str(config["consistency"]),
        "contrast": str(config["contrast"]),
    }
    if variant == "h_neg_only":
        weights.update(cfpos="0.0", hard="0.0", consistency="0.0", contrast="0.0")
    elif variant == "h_pair_no_cf":
        weights.update(hard="0.0", consistency="0.0", contrast="0.0")
    elif variant == "h_pair_neg_cf":
        weights.update(hard="0.0", contrast="0.0")
    elif variant == "h_pair_neg_cf_fp":
        weights.update(contrast="0.0")
    else:
        raise KeyError(variant)
    return weights


def strong_base(source: str) -> Path:
    return ROOT / (
        "supplement_results_v4/e6_strong_architecture_pilot/models/"
        f"{source}/csf50k_unetpp_resnet34_imagenet_320/seed0"
    )


def st_base(source: str, target: str, seed: int) -> Path:
    return ROOT / f"supplement_results_v4/e4_self_training_pilot/models/{source}_to_{target}/seed{seed}"


def model_root(family: str, source: str, target: str, seed: int, variant: str = "") -> Path:
    suffix = f"/{variant}" if variant else ""
    return OUT_ROOT / f"models/{family}/{source}_to_{target}/seed{seed}{suffix}"


def metric_path(family: str, source: str, target: str, seed: int, variant: str = "") -> Path:
    suffix = f"/{variant}.csv" if variant else "/metrics.csv"
    return OUT_ROOT / f"metrics/{family}/{source}_to_{target}/seed{seed}{suffix}"


def rdd_metric_dir(source: str, seed: int) -> Path:
    return OUT_ROOT / f"metrics/rdd_hneg/{source}/seed{seed}"


def guard_command(
    source: str,
    target: str,
    seed: int,
    base: Path,
    out_dir: Path,
    weights: dict[str, str],
    arch: str = "unet",
    encoder: str = "resnet18",
    image_size: int | None = None,
    batch_size: int | None = None,
    workers: int | None = None,
) -> list[str]:
    config = CORE.CONFIGS[target]
    effective_size = image_size or int(config["image_size"])
    effective_batch = batch_size or int(config["batch_size"])
    effective_workers = workers or int(config["workers"])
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
        rel(base / "best.pt"),
        "--out-dir",
        rel(out_dir),
        "--epochs",
        "1",
        "--batch-size",
        str(effective_batch),
        "--image-size",
        str(effective_size),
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
        str(effective_workers),
        "--arch",
        arch,
        "--encoder-name",
        encoder,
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
        weights["cfpos"],
        "--cf-neg-weight",
        weights["neg"],
        "--hard-neg-weight",
        weights["hard"],
        "--consistency-weight",
        weights["consistency"],
        "--contrast-weight",
        weights["contrast"],
        "--contrast-margin",
        "0.20",
    ]
    if bool(config["amp"]) or effective_size >= 320:
        command.insert(command.index("--real-repeat"), "--amp")
    return command


def fuse(base: Path, guard: Path, final: Path, alpha: float, metadata: dict[str, Any]) -> Path:
    if (final / "best.pt").exists() and (final / "run_config.json").exists():
        return final
    base_state = torch.load(base / "best.pt", map_location="cpu", weights_only=True)
    guard_state = torch.load(guard / "best.pt", map_location="cpu", weights_only=True)
    merged = {
        key: (1.0 - alpha) * value + alpha * guard_state[key]
        if torch.is_floating_point(value)
        else value
        for key, value in base_state.items()
    }
    final.mkdir(parents=True, exist_ok=True)
    torch.save(merged, final / "best.pt")
    config = json.loads((base / "run_config.json").read_text(encoding="utf-8"))
    config.update(metadata)
    config.update(
        {
            "base_run": rel(base),
            "guard_run": rel(guard),
            "fusion_alpha": alpha,
            "target_labels_used_for_pair_generation_or_selection": False,
            "counterfactual_validity": "support subset of surface and teacher-valid background",
        }
    )
    (final / "run_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    return final


def benchmark_eval(source: str, target: str, seed: int, final: Path, method: str, output: Path, image_size: int = 256) -> list[str]:
    return [
        PYTHON,
        "comparisons/scripts/evaluate_checkpoint_v2_fp.py",
        "--run-dir",
        rel(final),
        "--source",
        source,
        "--method",
        method,
        "--seed",
        str(seed),
        "--out-csv",
        rel(output),
        "--image-size",
        str(image_size),
        "--batch-size",
        "32" if image_size >= 320 else "96",
        "--num-workers",
        "6",
        "--target",
        f"{target}={CORE.DATASETS[target]}",
    ]


def rdd_eval(source: str, seed: int, final: Path, output: Path) -> list[str]:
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
        rel(output),
        "--method",
        "h_neg_only_rdd_native_safe_v6",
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


def full_weights(target: str) -> dict[str, str]:
    config = CORE.CONFIGS[target]
    return {
        "cfpos": str(config["cfpos"]),
        "neg": str(config["neg"]),
        "hard": str(config["hard"]),
        "consistency": str(config["consistency"]),
        "contrast": str(config["contrast"]),
    }


def run_e3(source: str, target: str, seed: int, variant: str, log: Path) -> None:
    output = metric_path("e3", source, target, seed, variant)
    if output.exists():
        return
    root = model_root("e3", source, target, seed, variant)
    guard = root / "guard"
    base = FORMAL.baseline(source, seed)
    weights = e3_weights(target, variant)
    if not (guard / "best.pt").exists():
        run_command(guard_command(source, target, seed, base, guard, weights), log)
    final = fuse(
        base,
        guard,
        root / "final",
        float(CORE.CONFIGS[target]["alpha"]),
        {
            "method_family": "E3-native-safe-v6",
            "source": source,
            "target": target,
            "seed": seed,
            "variant": variant,
            "variant_weights": weights,
            "counterfactual_manifest": rel(CORE.pair_root(source, target) / "manifest.jsonl"),
        },
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    run_command(benchmark_eval(source, target, seed, final, f"e3_native_safe_v6_{variant}", output), log)


def run_e6(source: str, target: str, log: Path) -> None:
    output = metric_path("e6", source, target, 0)
    if output.exists():
        return
    root = model_root("e6", source, target, 0)
    guard = root / "guard"
    base = strong_base(source)
    if not (guard / "best.pt").exists():
        run_command(
            guard_command(
                source,
                target,
                0,
                base,
                guard,
                full_weights(target),
                arch="unetplusplus",
                encoder="resnet34",
                image_size=320,
                batch_size=8,
                workers=6,
            ),
            log,
        )
    final = fuse(
        base,
        guard,
        root / "final",
        float(CORE.CONFIGS[target]["alpha"]),
        {
            "method_family": "CF-CrackGuard-strong-architecture-native-safe-v6",
            "source": source,
            "target": target,
            "seed": 0,
            "counterfactual_manifest": rel(CORE.pair_root(source, target) / "manifest.jsonl"),
        },
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    run_command(benchmark_eval(source, target, 0, final, "strong_arch_cf_crackguard_native_safe_v6", output, 320), log)


def run_ours_st(source: str, target: str, seed: int, log: Path) -> None:
    output = metric_path("ours_st", source, target, seed)
    if output.exists():
        return
    root = model_root("ours_st", source, target, seed)
    guard = root / "guard"
    base = st_base(source, target, seed)
    if not (guard / "best.pt").exists():
        run_command(guard_command(source, target, seed, base, guard, full_weights(target)), log)
    final = fuse(
        base,
        guard,
        root / "final",
        float(CORE.CONFIGS[target]["alpha"]),
        {
            "method_family": "CF-CrackGuard-plus-self-training-native-safe-v6",
            "source": source,
            "target": target,
            "seed": seed,
            "counterfactual_manifest": rel(CORE.pair_root(source, target) / "manifest.jsonl"),
        },
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    run_command(benchmark_eval(source, target, seed, final, "cf_crackguard_plus_self_training_native_safe_v6", output), log)


def run_rdd_hneg(source: str, seed: int, log: Path) -> None:
    output = rdd_metric_dir(source, seed)
    if (output / "rdd_summary.csv").exists():
        return
    root = model_root("rdd_hneg", source, "rdd2022_field", seed)
    guard = root / "guard"
    base = FORMAL.baseline(source, seed)
    weights = {"cfpos": "0.0", "neg": "0.05", "hard": "0.0", "consistency": "0.0", "contrast": "0.0"}
    if not (guard / "best.pt").exists():
        run_command(guard_command(source, "rdd2022_field", seed, base, guard, weights), log)
    final = fuse(
        base,
        guard,
        root / "final",
        0.30,
        {
            "method_family": "h-neg-only-RDD-native-safe-v6",
            "source": source,
            "target": "rdd2022_field",
            "seed": seed,
            "variant_weights": weights,
            "counterfactual_manifest": rel(CORE.pair_root(source, "rdd2022_field") / "manifest.jsonl"),
        },
    )
    run_command(rdd_eval(source, seed, final, output), log)


def build_jobs() -> list[dict[str, Any]]:
    jobs = []
    for source, target in CELLS:
        config = CORE.CONFIGS[target]
        work = int(config["samples"]) * int(config["image_size"])
        for seed in SEEDS:
            for variant in E3_VARIANTS:
                jobs.append(
                    {
                        "family": "e3",
                        "source": source,
                        "target": target,
                        "seed": seed,
                        "variant": variant,
                        "complete": metric_path("e3", source, target, seed, variant).exists(),
                        "ready": CORE.pair_complete(source, target)
                        and (FORMAL.baseline(source, seed) / "best.pt").exists(),
                        "estimated_work": work,
                    }
                )
            jobs.append(
                {
                    "family": "ours_st",
                    "source": source,
                    "target": target,
                    "seed": seed,
                    "variant": "",
                    "complete": metric_path("ours_st", source, target, seed).exists(),
                    "ready": CORE.pair_complete(source, target) and (st_base(source, target, seed) / "best.pt").exists(),
                    "estimated_work": work,
                }
            )
        jobs.append(
            {
                "family": "e6",
                "source": source,
                "target": target,
                "seed": 0,
                "variant": "",
                "complete": metric_path("e6", source, target, 0).exists(),
                "ready": CORE.pair_complete(source, target) and (strong_base(source) / "best.pt").exists(),
                "estimated_work": work,
            }
        )
    for source in SOURCES:
        for seed in SEEDS:
            jobs.append(
                {
                    "family": "rdd_hneg",
                    "source": source,
                    "target": "rdd2022_field",
                    "seed": seed,
                    "variant": "",
                    "complete": (rdd_metric_dir(source, seed) / "rdd_summary.csv").exists(),
                    "ready": CORE.pair_complete(source, "rdd2022_field")
                    and (FORMAL.baseline(source, seed) / "best.pt").exists(),
                    "estimated_work": 500000,
                }
            )
    jobs.sort(key=lambda item: item["estimated_work"], reverse=True)
    return jobs


def summarize() -> None:
    summary = OUT_ROOT / "summaries"
    summary.mkdir(parents=True, exist_ok=True)
    e3_frames = []
    for source, target in CELLS:
        for seed in SEEDS:
            for variant in E3_VARIANTS:
                frame = pd.read_csv(metric_path("e3", source, target, seed, variant))
                frame["e3_variant"] = variant
                e3_frames.append(frame)
            full_path = FORMAL.main_metric(source, target, seed)
            frame = pd.read_csv(full_path)
            frame["e3_variant"] = "full_clean"
            frame["reused_formal_main_checkpoint"] = True
            e3_frames.append(frame)
    if len(e3_frames) != 75:
        raise RuntimeError(f"Expected 75 E3 frames, found {len(e3_frames)}")
    e3 = pd.concat(e3_frames, ignore_index=True)
    e3.to_csv(summary / "e3_all_75_rows.csv", index=False)
    e3_metrics = [name for name in ["dice", "cldice", "boundary_f1", "fp_rate", "hard_bg_fp_rate"] if name in e3]
    e3.groupby("e3_variant")[e3_metrics].agg(["mean", "std", "count"]).to_csv(summary / "e3_variant_summary.csv")

    e6 = pd.concat([pd.read_csv(metric_path("e6", source, target, 0)) for source, target in CELLS], ignore_index=True)
    e6.to_csv(summary / "e6_ours_5_rows.csv", index=False)
    ours_st = pd.concat(
        [pd.read_csv(metric_path("ours_st", source, target, seed)) for source, target in CELLS for seed in SEEDS],
        ignore_index=True,
    )
    ours_st.to_csv(summary / "ours_st_15_rows.csv", index=False)
    rdd = pd.concat(
        [
            pd.read_csv(rdd_metric_dir(source, seed) / "rdd_summary.csv")
            for source in SOURCES
            for seed in SEEDS
        ],
        ignore_index=True,
    )
    rdd.to_csv(summary / "rdd_hneg_all_rows.csv", index=False)
    primary = rdd[(rdd["threshold_mode"] == "source_val") & (rdd["min_area"] == 25)]
    primary.to_csv(summary / "rdd_hneg_primary_15_rows.csv", index=False)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    jobs = build_jobs()
    RUN_ROOT.mkdir(parents=True, exist_ok=True)
    report = {
        "jobs": len(jobs),
        "complete": sum(job["complete"] for job in jobs),
        "ready": sum(job["ready"] and not job["complete"] for job in jobs),
        "e3_training_jobs": sum(job["family"] == "e3" for job in jobs),
        "e3_full_clean_reused": 15,
        "e6_jobs": sum(job["family"] == "e6" for job in jobs),
        "ours_st_jobs": sum(job["family"] == "ours_st" for job in jobs),
        "rdd_hneg_jobs": sum(job["family"] == "rdd_hneg" for job in jobs),
        "target_labels_used": False,
    }
    (RUN_ROOT / "job_manifest.json").write_text(json.dumps(jobs, indent=2), encoding="utf-8")
    (RUN_ROOT / "dry_run_summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    if args.dry_run:
        return
    if not all(job["ready"] or job["complete"] for job in jobs):
        raise RuntimeError("One or more formal extra jobs are blocked")
    state("start", **report)
    for index, job in enumerate(jobs, start=1):
        if job["complete"]:
            continue
        family = job["family"]
        source, target, seed = job["source"], job["target"], job["seed"]
        variant = job["variant"]
        log = RUN_ROOT / f"logs/{family}__{source}_to_{target}__seed{seed}__{variant or 'full'}.log"
        state("job_start", index=index, total=len(jobs), **{key: job[key] for key in ["family", "source", "target", "seed", "variant"]})
        if family == "e3":
            run_e3(source, target, seed, variant, log)
        elif family == "e6":
            run_e6(source, target, log)
        elif family == "ours_st":
            run_ours_st(source, target, seed, log)
        elif family == "rdd_hneg":
            run_rdd_hneg(source, seed, log)
        else:
            raise KeyError(family)
        state("job_done", index=index, total=len(jobs), **{key: job[key] for key in ["family", "source", "target", "seed", "variant"]})
    summarize()
    done = {
        "status": "all_done",
        "jobs": len(jobs),
        "e3_rows": 75,
        "e6_rows": 5,
        "ours_st_rows": 15,
        "rdd_hneg_primary_rows": 15,
        "target_labels_used": False,
        "completed_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    (OUT_ROOT / "all_done.json").write_text(json.dumps(done, indent=2), encoding="utf-8")
    state("all_done", **done)


if __name__ == "__main__":
    main()
