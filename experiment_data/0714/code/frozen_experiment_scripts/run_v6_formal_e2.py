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


def find_root() -> Path:
    current = Path(__file__).resolve()
    for parent in current.parents:
        if (parent / "pyproject.toml").exists() and (parent / "database").exists():
            return parent
    raise RuntimeError("Could not locate project root")


ROOT = find_root()
PYTHON = "python"
OUT_ROOT = ROOT / "supplement_results_v6/formal_e2"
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
E3_VARIANTS = ["h_neg_only", "h_pair_no_cf", "h_pair_neg_cf", "h_pair_neg_cf_fp", "full_clean"]
TARGET_COUNTS = {"cracktree260": 52, "crack500": 1124, "crackls315": 32, "cfd": 24, "s2ds_crack": 27}


def load_module(name: str, relative_path: str):
    path = ROOT / relative_path
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


FORMAL = load_module("v6_formal_core_e2", "supplement_experiments_20260713/scripts/run_v6_formal_main_rdd.py")
EXTRAS = load_module("v6_extras_core_e2", "supplement_experiments_20260713/scripts/run_v6_formal_extras.py")
CORE = FORMAL.CORE


def rel(path: Path) -> str:
    return str(path.relative_to(ROOT)).replace("\\", "/")


def state(event: str, **payload: Any) -> None:
    RUN_ROOT.mkdir(parents=True, exist_ok=True)
    row = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "event": event, **payload}
    with STATE.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(row, flush=True)


def model_path(family: str, source: str, target: str, seed: int, variant: str = "") -> Path:
    if family == "main":
        return FORMAL.main_model(source, target, seed) / "final"
    if family == "e3":
        if variant == "full_clean":
            return FORMAL.main_model(source, target, seed) / "final"
        return EXTRAS.model_root("e3", source, target, seed, variant) / "final"
    if family == "ours_st":
        return EXTRAS.model_root("ours_st", source, target, seed) / "final"
    raise KeyError(family)


def output_dir(family: str, source: str, target: str, seed: int, variant: str = "") -> Path:
    suffix = f"/{variant}" if variant else ""
    return OUT_ROOT / f"jobs/{family}/{source}_to_{target}/seed{seed}{suffix}"


def eval_command(job: dict[str, Any]) -> list[str]:
    method = job["family"] if not job["variant"] else f"{job['family']}_{job['variant']}"
    return [
        PYTHON,
        "supplement_experiments_20260710/scripts/evaluate_checkpoint_target_test_fp_froc_v4.py",
        "--run-dir",
        rel(job["run_dir"]),
        "--source",
        job["source"],
        "--target",
        job["target"],
        "--target-manifest",
        CORE.DATASETS[job["target"]],
        "--method",
        method,
        "--seed",
        str(job["seed"]),
        "--out-dir",
        rel(job["out_dir"]),
        "--image-size",
        "256",
        "--batch-size",
        "48",
        "--num-workers",
        "6",
        "--ignore-dilation-px",
        "3",
        "--min-region-areas",
        "16,64,128",
        "--min-gt-component-area",
        "8",
        "--gt-component-overlap",
        "0.10",
    ]


def job_row(family: str, source: str, target: str, seed: int, variant: str = "") -> dict[str, Any]:
    run_dir = model_path(family, source, target, seed, variant)
    out_dir = output_dir(family, source, target, seed, variant)
    return {
        "family": family,
        "source": source,
        "target": target,
        "seed": seed,
        "variant": variant,
        "run_dir": run_dir,
        "out_dir": out_dir,
        "ready": (run_dir / "best.pt").exists() and (run_dir / "run_config.json").exists(),
        "complete": (out_dir / "fp_froc_summary.csv").exists(),
        "estimated_work": TARGET_COUNTS[target],
    }


def build_jobs() -> list[dict[str, Any]]:
    jobs = []
    for source in SOURCES:
        for target in SOURCES:
            for seed in SEEDS:
                jobs.append(job_row("main", source, target, seed))
    for source, target in CELLS:
        for seed in SEEDS:
            for variant in E3_VARIANTS:
                jobs.append(job_row("e3", source, target, seed, variant))
            jobs.append(job_row("ours_st", source, target, seed))
    jobs.sort(key=lambda item: item["estimated_work"], reverse=True)
    return jobs


def run_job(job: dict[str, Any]) -> None:
    label = job["family"] if not job["variant"] else f"{job['family']}_{job['variant']}"
    log_path = RUN_ROOT / f"logs/{label}__{job['source']}_to_{job['target']}__seed{job['seed']}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    job["out_dir"].mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = "0"
    env["HF_HUB_OFFLINE"] = "1"
    command = eval_command(job)
    with log_path.open("ab") as log:
        log.write(("COMMAND " + " ".join(command) + "\n").encode())
        log.flush()
        code = subprocess.Popen(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT).wait()
    if code != 0:
        raise RuntimeError(f"E2 command failed ({code}); inspect {rel(log_path)}")


def summarize() -> None:
    paths = sorted((OUT_ROOT / "jobs").glob("**/fp_froc_summary.csv"))
    if len(paths) != 165:
        raise RuntimeError(f"Expected 165 E2 summaries, found {len(paths)}")
    frames = []
    for path in paths:
        frame = pd.read_csv(path)
        frame["artifact_path"] = rel(path)
        frames.append(frame)
    rows = pd.concat(frames, ignore_index=True)
    summary = OUT_ROOT / "summaries"
    summary.mkdir(parents=True, exist_ok=True)
    rows.to_csv(summary / "affected_e2_all_rows.csv", index=False)
    source_val = rows[
        (rows["min_region_area"] == 16)
        & (rows["is_source_val_operating_point"] == True)  # noqa: E712
    ]
    source_val.to_csv(summary / "affected_e2_source_val_operating_points.csv", index=False)
    froc = rows[(rows["min_region_area"] == 16) & (rows["is_froc_grid"] == True)]  # noqa: E712
    froc.to_csv(summary / "affected_e2_froc_grid.csv", index=False)
    report = {
        "outputs": len(paths),
        "all_rows": len(rows),
        "source_val_rows": len(source_val),
        "froc_rows": len(froc),
    }
    (summary / "verification.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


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
        "main_jobs": sum(job["family"] == "main" for job in jobs),
        "e3_jobs": sum(job["family"] == "e3" for job in jobs),
        "ours_st_jobs": sum(job["family"] == "ours_st" for job in jobs),
        "prediction_masks_written": False,
    }
    serializable = [{**job, "run_dir": rel(job["run_dir"]), "out_dir": rel(job["out_dir"])} for job in jobs]
    (RUN_ROOT / "job_manifest.json").write_text(json.dumps(serializable, indent=2), encoding="utf-8")
    (RUN_ROOT / "dry_run_summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    if args.dry_run:
        return
    if not all(job["ready"] or job["complete"] for job in jobs):
        raise RuntimeError("One or more formal E2 jobs are blocked")
    state("start", **report)
    for index, job in enumerate(jobs, start=1):
        if job["complete"]:
            continue
        fields = {key: job[key] for key in ["family", "source", "target", "seed", "variant"]}
        state("job_start", index=index, total=len(jobs), **fields)
        run_job(job)
        state("job_done", index=index, total=len(jobs), **fields)
    summarize()
    done = {
        "status": "all_done",
        "outputs": 165,
        "prediction_masks_written": False,
        "completed_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    (OUT_ROOT / "all_done.json").write_text(json.dumps(done, indent=2), encoding="utf-8")
    state("all_done", **done)


if __name__ == "__main__":
    main()
