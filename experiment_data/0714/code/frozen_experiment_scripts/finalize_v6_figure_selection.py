#!/usr/bin/env python3
"""Freeze the manually inspected V6 Fig. 12 examples without outcome metrics."""

from __future__ import annotations

import csv
import hashlib
import json
import shutil
from pathlib import Path
import sys


def find_root() -> Path:
    current = Path(__file__).resolve()
    for parent in current.parents:
        if (parent / "pyproject.toml").exists() and (parent / "database").exists():
            if str(parent) not in sys.path:
                sys.path.insert(0, str(parent))
            return parent
    raise RuntimeError("Could not locate project root")


ROOT = find_root()
SELECTION_ROOT = ROOT / "supplement_results_v6/figure_selection"
FINAL_ROOT = SELECTION_ROOT / "final_visual_assets"
CHOICES = {
    ("cfd", "s2ds_crack"): (1, "homogeneous concrete support; injected core is visually separated from the background seam"),
    ("crack500", "crackls315"): (3, "cleanest asphalt background among the locked top three; injected core is easy to distinguish"),
    ("crackls315", "cfd"): (1, "native crack remains visible as a hard background while the intervention is spatially separate"),
    ("cracktree260", "crack500"): (3, "native crack is confined to the frame edge and the injected core is centered on material surface"),
    ("s2ds_crack", "cracktree260"): (1, "intervention remains inside teacher-valid surface and is distinct from native crack structure"),
    ("crackls315", "rdd2022_field"): (1, "intervention is wholly on the road and does not cross vehicles, buildings, sky, or sidewalk"),
    ("cfd", "rdd2022_field"): (1, "continuous injected structure is wholly within the road ROI with no off-road crossing"),
}
FIELDS = {
    "positive_image": "i_plus",
    "negative_image": "i0",
    "label": "injected_mask",
    "support_mask": "support",
    "surface_mask": "surface",
    "valid_mask": "valid",
    "ignore_mask": "ignore",
}


def resolve(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def main() -> None:
    candidates = list(
        csv.DictReader((SELECTION_ROOT / "top10_candidates_per_route.csv").open(encoding="utf-8"))
    )
    by_key = {(row["source"], row["target"], int(row["rank"])): row for row in candidates}
    selected = []
    for (source, target), (rank, reason) in CHOICES.items():
        row = dict(by_key[(source, target, rank)])
        if str(row["eligible"]).lower() != "true":
            raise RuntimeError(f"Ineligible final figure choice: {source}->{target}, rank {rank}")
        for field, expected in [
            ("support_valid_overlap", 1.0),
            ("support_surface_overlap", 1.0),
            ("support_ignore_overlap", 0.0),
            ("outside_support_changed", 0.0),
        ]:
            if float(row[field]) != expected:
                raise RuntimeError(f"QC mismatch for {source}->{target}: {field}={row[field]}")
        row["automated_candidate_rank"] = rank
        row["manual_visual_review"] = "passed"
        row["manual_selection_reason"] = reason
        row["outcome_metrics_used"] = False
        row["target_labels_used"] = False
        selected.append(row)

    if FINAL_ROOT.exists():
        shutil.rmtree(FINAL_ROOT)
    FINAL_ROOT.mkdir(parents=True)
    asset_rows = []
    for row in selected:
        route = f"{row['source']}_to_{row['target']}"
        sample = row["sample_id"].replace("/", "_")
        destination = FINAL_ROOT / route
        destination.mkdir(parents=True, exist_ok=True)
        for field, label in FIELDS.items():
            source = resolve(row[field])
            output = destination / f"{sample}__{label}{source.suffix.lower()}"
            shutil.copy2(source, output)
            asset_rows.append(
                {
                    "source": row["source"],
                    "target": row["target"],
                    "sample_id": row["sample_id"],
                    "asset": label,
                    "path": output.relative_to(ROOT).as_posix(),
                    "sha256": digest(output),
                    "bytes": output.stat().st_size,
                }
            )

    fields = list(selected[0])
    with (SELECTION_ROOT / "final_visual_selection.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(selected)
    with (SELECTION_ROOT / "final_visual_asset_manifest.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(asset_rows[0]))
        writer.writeheader()
        writer.writerows(asset_rows)
    (SELECTION_ROOT / "final_visual_selection_protocol.json").write_text(
        json.dumps(
            {
                "status": "passed",
                "routes": len(selected),
                "assets": len(asset_rows),
                "selection_pool": "top three candidates from outcome-independent geometric QC",
                "selection_basis": "visual background clarity and physical placement plausibility only",
                "outcome_metrics_used": False,
                "target_labels_used": False,
                "reviewer": "Codex technical visual QA; final author confirmation required before publication",
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(json.dumps({"selected": len(selected), "assets": len(asset_rows)}, indent=2))


if __name__ == "__main__":
    main()
