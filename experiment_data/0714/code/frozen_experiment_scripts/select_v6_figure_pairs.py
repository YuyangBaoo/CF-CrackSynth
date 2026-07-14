from __future__ import annotations

import csv
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image


def find_root() -> Path:
    current = Path(__file__).resolve()
    for parent in current.parents:
        if (parent / "pyproject.toml").exists() and (parent / "database").exists():
            if str(parent) not in sys.path:
                sys.path.insert(0, str(parent))
            return parent
    raise RuntimeError("Could not locate project root")


ROOT = find_root()
PAIR_ROOT = ROOT / "supplement_results_v6/pilot/pairs"
OUT_ROOT = ROOT / "supplement_results_v6/figure_selection"
ROUTES = [
    ("cfd", "s2ds_crack", "benchmark"),
    ("crack500", "crackls315", "benchmark"),
    ("crackls315", "cfd", "benchmark"),
    ("cracktree260", "crack500", "benchmark"),
    ("s2ds_crack", "cracktree260", "benchmark"),
    ("crackls315", "rdd2022_field", "rdd"),
    ("cfd", "rdd2022_field", "rdd"),
]


def resolve(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def load_mask(path: Path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("L")) > 0


def load_rgb(path: Path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("RGB"), dtype=np.int16)


def geometry(mask: np.ndarray) -> dict[str, float]:
    ys, xs = np.where(mask)
    if ys.size == 0:
        return {"area_fraction": 0.0, "centroid_y": 0.0, "centroid_x": 0.0, "bbox_h": 0.0, "bbox_w": 0.0}
    height, width = mask.shape
    return {
        "area_fraction": float(mask.mean()),
        "centroid_y": float(ys.mean() / height),
        "centroid_x": float(xs.mean() / width),
        "bbox_h": float((ys.max() - ys.min() + 1) / height),
        "bbox_w": float((xs.max() - xs.min() + 1) / width),
    }


def candidate(row: dict, source: str, target: str, mode: str) -> dict:
    label = load_mask(resolve(row["label"]))
    support = load_mask(resolve(row["support_mask"]))
    valid = load_mask(resolve(row["valid_mask"]))
    ignore = load_mask(resolve(row["ignore_mask"]))
    surface = load_mask(resolve(row["surface_mask"]))
    positive = load_rgb(resolve(row["image"]))
    negative = load_rgb(resolve(row["negative_image"]))
    difference = np.max(np.abs(positive - negative), axis=2)
    values = difference[support]
    metrics = geometry(label)
    metrics.update(
        {
            "source": source,
            "target": target,
            "mode": mode,
            "sample_id": row["sample_id"],
            "background_sample_id": row["background_sample_id"],
            "mask_id": row["mask_id"],
            "positive_image": row["image"],
            "negative_image": row["negative_image"],
            "label": row["label"],
            "valid_mask": row["valid_mask"],
            "ignore_mask": row["ignore_mask"],
            "support_mask": row["support_mask"],
            "surface_mask": row["surface_mask"],
            "ignore_fraction": float(ignore.mean()),
            "surface_fraction": float(surface.mean()),
            "valid_fraction": float(valid.mean()),
            "support_valid_overlap": float((support & valid).sum() / max(1, int(support.sum()))),
            "support_surface_overlap": float((support & surface).sum() / max(1, int(support.sum()))),
            "support_ignore_overlap": float((support & ignore).sum() / max(1, int(support.sum()))),
            "outside_support_changed": int(np.count_nonzero(difference[~support])),
            "residual_mean_inside": float(values.mean()) if values.size else 0.0,
            "residual_max_inside": int(values.max()) if values.size else 0,
        }
    )
    bbox_max = max(metrics["bbox_h"], metrics["bbox_w"])
    if mode == "rdd":
        score = (
            abs(metrics["centroid_y"] - 0.72) * 5.0
            + abs(bbox_max - 0.16) * 4.0
            + abs(metrics["area_fraction"] - 0.0020) * 50.0
            + metrics["ignore_fraction"] * 3.0
            + abs(metrics["residual_mean_inside"] - 20.0) / 80.0
        )
        eligible = (
            0.52 <= metrics["centroid_y"] <= 0.90
            and 0.06 <= bbox_max <= 0.30
            and 0.0004 <= metrics["area_fraction"] <= 0.010
            and metrics["surface_fraction"] >= 0.05
        )
    else:
        score = (
            abs(metrics["centroid_y"] - 0.52) * 2.5
            + abs(metrics["centroid_x"] - 0.50) * 1.5
            + abs(bbox_max - 0.28) * 3.0
            + abs(metrics["area_fraction"] - 0.0040) * 35.0
            + metrics["ignore_fraction"] * 2.0
            + abs(metrics["residual_mean_inside"] - 20.0) / 100.0
        )
        eligible = (
            0.18 <= metrics["centroid_y"] <= 0.84
            and 0.15 <= bbox_max <= 0.52
            and 0.0005 <= metrics["area_fraction"] <= 0.020
        )
    eligible = eligible and metrics["support_valid_overlap"] == 1.0
    eligible = eligible and metrics["support_surface_overlap"] == 1.0
    eligible = eligible and metrics["support_ignore_overlap"] == 0.0
    eligible = eligible and metrics["outside_support_changed"] == 0
    metrics["bbox_max"] = bbox_max
    metrics["eligible"] = bool(eligible)
    metrics["selection_score"] = float(score)
    return metrics


def main() -> None:
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    all_rows = []
    selected = []
    for source, target, mode in ROUTES:
        manifest = PAIR_ROOT / f"{source}_to_{target}/manifest.jsonl"
        records = [json.loads(line) for line in manifest.read_text(encoding="utf-8").splitlines() if line.strip()]
        rows = [candidate(row, source, target, mode) for row in records]
        rows.sort(key=lambda item: (not item["eligible"], item["selection_score"], item["sample_id"]))
        for rank, row in enumerate(rows[:10], start=1):
            row["rank"] = rank
            all_rows.append(row)
        eligible_rows = [row for row in rows if row["eligible"]]
        if not eligible_rows:
            raise RuntimeError(f"No eligible figure pair for {source}->{target}")
        winner = dict(eligible_rows[0])
        winner["rank"] = 1
        selected.append(winner)

    fields = sorted({key for row in all_rows for key in row})
    with (OUT_ROOT / "top10_candidates_per_route.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(all_rows)
    fields = sorted({key for row in selected for key in row})
    with (OUT_ROOT / "selected_pairs.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(selected)
    (OUT_ROOT / "selection_protocol.json").write_text(
        json.dumps(
            {
                "status": "candidate_selection_complete",
                "routes": len(ROUTES),
                "selected": len(selected),
                "outcome_metrics_used": False,
                "target_labels_used": False,
                "hard_requirements": [
                    "support_valid_overlap=1",
                    "support_surface_overlap=1",
                    "support_ignore_overlap=0",
                    "outside_support_changed=0",
                ],
                "manual_visual_review_required": True,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(json.dumps({"selected": len(selected), "output": str(OUT_ROOT)}, indent=2))


if __name__ == "__main__":
    main()
